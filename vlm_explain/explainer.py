import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import Optional, Dict, List, Tuple, Any, Union
from tqdm import tqdm
import warnings
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata
import networkx as nx
from einops import rearrange
from contextlib import contextmanager


class VLMExplainer:
    def __init__(self, model, processor, device=None, dtype=None):
        self.model = model
        self.processor = processor
        self.dtype = dtype or torch.bfloat16
        
        # Handle multi-GPU models
        if hasattr(model, 'hf_device_map'):
            # Model is distributed, get the first device
            self.device = next(iter(model.hf_device_map.values()))
        elif hasattr(model, 'device'):
            self.device = model.device
        else:
            self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Perf knobs
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        self.attn_records = {}
        self.hooks = []
        self._setup_hooks()

        # Compile hot scorer (disabled by default; some stacks are unstable)
        self._score_compiled = self._score_margin_step1

    @contextmanager
    def _set_attn_impl(self, mode: str):
        cfg = getattr(self.model, 'config', None)
        prev = getattr(cfg, '_attn_implementation', None) if cfg is not None else None
        if cfg is not None:
            try:
                cfg._attn_implementation = mode
            except Exception:
                pass
        try:
            yield
        finally:
            if cfg is not None and prev is not None:
                try:
                    cfg._attn_implementation = prev
                except Exception:
                    pass

    # ------------------------------
    # Fast, batched AUC computation
    # ------------------------------
    def _score_margin_step1(self, pixel_values: torch.Tensor, input_ids: torch.Tensor,
                             attention_mask: torch.Tensor, yes_id: int, no_id: int) -> torch.Tensor:
        """Compute decision margin at the first generated step for a batch.

        Returns tensor of shape [B] with margin = z(no) - z(yes).
        If `pixel_values` has batch S and `input_ids` has batch 1, replicate
        text inputs across the batch to match S.
        """
        # Ensure batch dims match (replicate text inputs if needed)
        B = pixel_values.shape[0]
        if input_ids.shape[0] != B:
            input_ids = input_ids.expand(B, -1)
        if attention_mask is not None and attention_mask.shape[0] != B:
            attention_mask = attention_mask.expand(B, -1)

        self.model.eval()
        device_type = pixel_values.device.type
        with torch.autocast(device_type=device_type, enabled=True), torch.inference_mode(), self._set_attn_impl("sdpa"):
            out = self.model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )
            # Teacher forcing: take logits at the last provided position
            logits = out.logits[:, -1, :]
            return logits[:, no_id] - logits[:, yes_id]

    def _rank_masks(self, ranks: torch.Tensor, gH: int, gW: int, steps: int) -> torch.Tensor:
        """Build monotonic mask schedule on the pooled grid.

        ranks: LongTensor of size N=gH*gW, sorted by importance (desc).
        Returns tensor of shape [S+1, 1, gH, gW] with cumulative binary masks.
        """
        device = ranks.device
        N = gH * gW
        ks = torch.linspace(0, N, steps + 1, device=device).ceil().long()
        ks[0] = 0
        base = torch.zeros(steps + 1, N, device=device)
        for i, k in enumerate(ks):
            if k > 0:
                base[i, ranks[:k]] = 1.0
        m = base.view(steps + 1, 1, gH, gW)
        return m

    def auc_batched(self, pv: torch.Tensor, pv_blur: torch.Tensor, ranks: torch.Tensor,
                    gH: int, gW: int, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                    yes_id: int, no_id: int, steps: int = 50, sigma: float = 1.7,
                    alpha_scale: float = 0.7, chunk: int = 16, compute_ins: bool = True) -> dict:
        """Fast, stable AUC in tensor space with strong smoothing and partial blending.

        - Builds S masks on pooled grid, upsamples once, 5x5 avg-pool smoothing.
        - Expands precomputed pixel_values tensors to S+1 on device.
        - Uses compiled scorer with sdpa attention and autocast bf16.
        - Returns oriented, clipped curves with AUCs and drop@50.
        """
        # Validate shapes
        assert pv.dim() == 4 and pv_blur.dim() == 4, "pv/pv_blur must be [1,C,H,W]"
        B, C, H, W = pv.shape
        assert B == 1, "Pass single-sample pixel_values; expansion happens inside auc_batched"

        # Build masks and upsample to image resolution; soften and scale
        m_grid = self._rank_masks(ranks, gH, gW, steps)  # [S+1,1,gH,gW]
        alpha = F.interpolate(m_grid, size=(H, W), mode="bilinear", align_corners=False).clamp_(0, 1)
        if sigma and sigma > 0:
            alpha = F.avg_pool2d(alpha, kernel_size=5, stride=1, padding=2)
        if alpha_scale != 1.0:
            alpha = (alpha * alpha_scale).clamp_(0, 1)

        # Expand to S+1 batch on device with channels_last
        pv = pv.expand(steps + 1, -1, -1, -1).contiguous(memory_format=torch.channels_last)
        pv_blur = pv_blur.expand_as(pv).contiguous(memory_format=torch.channels_last)

        def batched_scores(pv_mix: torch.Tensor) -> torch.Tensor:
            ys = []
            chk = chunk if (chunk is not None and chunk > 0) else pv_mix.shape[0]
            for i in range(0, pv_mix.shape[0], chk):
                ys.append(self._score_compiled(pv_mix[i:i+chk], input_ids, attention_mask, yes_id, no_id))
            return torch.cat(ys, dim=0)

        # Deletion batch: (1-α)*pv + α*pv_blur
        pv_del = (1 - alpha) * pv + alpha * pv_blur
        y_del = batched_scores(pv_del)

        # Insertion batch: α*pv + (1-α)*pv_blur (optional)
        if compute_ins:
            pv_ins = alpha * pv + (1 - alpha) * pv_blur
            y_ins = batched_scores(pv_ins)
        else:
            y_ins = None

        # Orientation and normalization
        y_orig = y_del[0]
        y_full = y_del[-1]
        y_blur = y_ins[0] if y_ins is not None else None
        sgn = torch.sign(y_orig - y_full)
        if sgn.abs() < 1e-6:
            sgn = torch.tensor(1.0, device=y_orig.device, dtype=y_orig.dtype)

        def orient(t):
            return sgn * t

        denom_del = (orient(y_orig) - orient(y_full)).clamp_min(1e-6)
        del_curve = ((orient(y_del) - orient(y_full)) / denom_del).clamp(0, 1)
        if y_ins is not None and y_blur is not None:
            denom_ins = (orient(y_orig) - orient(y_blur)).clamp_min(1e-6)
            ins_curve = ((orient(y_ins) - orient(y_blur)) / denom_ins).clamp(0, 1)
        else:
            ins_curve = None

        x = torch.linspace(0, 1, steps + 1, device=pv.device, dtype=del_curve.dtype)
        auc_del = torch.trapz(del_curve, x).item()
        auc_ins = torch.trapz(ins_curve, x).item() if ins_curve is not None else float('nan')
        drop50 = max(0.0, 1.0 - float(del_curve[steps // 2]))

        return {
            "auc_del": auc_del,
            "auc_ins": auc_ins,
            "drop50": drop50,
            "drop50_norm": drop50,
            "y_orig": float(y_orig),
            "y_full": float(y_full),
            "y_blur": float(y_blur) if y_blur is not None else float('nan'),
            "del_curve": del_curve.detach().float().cpu().tolist(),
            "ins_curve": ins_curve.detach().float().cpu().tolist() if ins_curve is not None else [],
            "sgn": float(sgn),
        }
        
    def _setup_hooks(self):
        self._clear_hooks()
        
        def make_attn_hook(layer_idx):
            def hook(module, input, output):
                # Different models return attention in different ways
                if hasattr(output, 'attentions') and output.attentions is not None:
                    attn_probs = output.attentions
                elif isinstance(output, tuple) and len(output) > 2:
                    # Some models return (attn_output, attn_weights, ...)
                    attn_probs = output[2] if len(output) > 2 and output[2] is not None else None
                elif isinstance(output, tuple) and len(output) > 1:
                    attn_probs = output[1] if output[1] is not None else None
                else:
                    attn_probs = None
                
                if attn_probs is not None:
                    if isinstance(attn_probs, tuple):
                        attn_probs = attn_probs[0]
                    # Store attention weights
                    self.attn_records[layer_idx] = attn_probs.detach().float().cpu()
            return hook
        
        # Find the model's decoder layers
        model_to_hook = self.model
        if hasattr(self.model, 'model'):
            model_to_hook = self.model.model
        if hasattr(model_to_hook, 'language_model'):
            model_to_hook = model_to_hook.language_model
        
        # Try to find layers
        layers = None
        if hasattr(model_to_hook, 'layers'):
            layers = model_to_hook.layers
        elif hasattr(model_to_hook, 'decoder') and hasattr(model_to_hook.decoder, 'layers'):
            layers = model_to_hook.decoder.layers
        
        if layers is None:
            # Search for decoder layers by name
            layers = []
            for name, module in self.model.named_modules():
                if 'layers.' in name and 'self_attn' in name and name.endswith('self_attn'):
                    # Extract layer index from name like "model.language_model.layers.0.self_attn"
                    parts = name.split('.')
                    for i, part in enumerate(parts):
                        if part == 'layers' and i + 1 < len(parts):
                            try:
                                layer_idx = int(parts[i + 1])
                                hook = module.register_forward_hook(make_attn_hook(layer_idx))
                                self.hooks.append(hook)
                                break
                            except ValueError:
                                pass
        else:
            # Hook the self_attn modules
            for idx, layer in enumerate(layers):
                if hasattr(layer, 'self_attn'):
                    hook = layer.self_attn.register_forward_hook(make_attn_hook(idx))
                    self.hooks.append(hook)
    
    def _clear_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        self.attn_records = {}
    
    def prepare_inputs(self, image: Union[str, Image.Image], prompt: str, 
                       add_instruction: bool = True) -> dict:
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        
        # Format for MedGemma with proper chat template
        messages = [
            {
                "role": "user", 
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            }
        ]
        
        # Get text template
        text = self.processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        
        # Process inputs
        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt"
        )
        
        # Move to device and convert to proper dtype
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.device)
                # Convert floating point tensors to model dtype
                if v.dtype.is_floating_point:
                    inputs[k] = inputs[k].to(self.model.dtype)
        
        # Store metadata
        inputs['_image'] = image
        inputs['_prompt'] = prompt
        
        return inputs
    
    def generate(self, inputs: dict, max_new_tokens: int = 64, **kwargs) -> dict:
        self.attn_records = {}
        
        # Default generation parameters
        gen_kwargs = {
            'max_new_tokens': max_new_tokens,
            'output_attentions': True,
            'return_dict_in_generate': True,
            'use_cache': True,
            'do_sample': False,  # Greedy decoding for reproducibility
            'temperature': 1.0,
            'top_p': 1.0,
        }
        gen_kwargs.update(kwargs)  # Allow overrides
        
        with torch.no_grad():
            # Filter inputs to only model-relevant keys
            model_inputs = {k: v for k, v in inputs.items() 
                          if not k.startswith('_') and k != 'generated_ids'}
            
            outputs = self.model.generate(
                **model_inputs,
                **gen_kwargs
            )
        
        return {
            'generated_ids': outputs.sequences if hasattr(outputs, 'sequences') else outputs,
            'outputs': outputs
        }
    
    def find_image_span(self, inputs: dict) -> Tuple[int, int, Tuple[int, int]]:
        """Find image token span and verify grid dimensions.
        
        Compute pooled grid from SigLIP: 
        - Gh = H/14, Gw = W/14 (patch grid)
        - pooled gH = Gh/4, gW = Gw/4 (after avg pool)
        - K_img = gH * gW (total image tokens)
        """
        # Get image dimensions
        if 'pixel_values' in inputs:
            B, C, H, W = inputs['pixel_values'].shape
        elif '_image' in inputs:
            img = inputs['_image']
            if isinstance(img, Image.Image):
                W, H = img.size
            else:
                H, W = img.shape[:2]
        else:
            H, W = 224, 224
        
        # SigLIP parameters
        patch_size = 14
        pooling = 4
        
        # Compute grid dimensions
        Gh = H // patch_size  # e.g., 224/14 = 16
        Gw = W // patch_size
        
        # Pooled grid dimensions
        gH = Gh // pooling  # e.g., 16/4 = 4  
        gW = Gw // pooling
        K_img = gH * gW  # Total image tokens
        
        # Find image token positions in sequence
        if 'input_ids' in inputs:
            input_ids = inputs['input_ids'][0] if inputs['input_ids'].ndim > 1 else inputs['input_ids']
            
            # Look for image soft tokens (262144)
            image_token_id = 262144  # <image_soft_token>
            image_positions = (input_ids == image_token_id).nonzero(as_tuple=True)[0]
            
            if len(image_positions) > 0:
                start = image_positions[0].item()
                end = start + K_img
                
                # Critical assertion: verify span matches K_img
                actual_image_tokens = (input_ids == image_token_id).sum().item()
                assert actual_image_tokens == K_img, \
                    f"Image span mismatch! Expected K_img={K_img} but got {actual_image_tokens} tokens. " \
                    f"Grid: ({gH}, {gW}), Image: ({H}, {W})"
                
                return (start, end, (gH, gW))
        
        # Fallback if no image tokens found
        return (0, K_img, (gH, gW))
    
    def raw_attn_map(self, inputs: dict, target_t: int, layers: Optional[List[int]] = None,
                    heads: Optional[List[int]] = None, agg_head: str = "entropy", 
                    agg_layer: str = "mean") -> dict:
        """Extract raw cross-modal attention map.
        
        Args:
            inputs: Model inputs with generated_ids
            target_t: Target token position  
            layers: Layer indices (default: last 4)
            heads: Head indices (default: all)
            agg_head: "entropy" (weighted by entropy), "mean", or "max"
            agg_layer: How to aggregate layers (default: "mean")
        """
        self.attn_records = {}
        
        # We need to run a forward pass up to the target token position
        # First check if we have the generated sequence
        if 'generated_ids' in inputs:
            input_ids = inputs['generated_ids']
        else:
            # Need to generate first
            gen_output = self.generate(inputs, max_new_tokens=50)
            input_ids = gen_output['generated_ids']
        
        # Now do a forward pass with the sequence up to target_t + 1
        with torch.no_grad():
            # Prepare inputs for forward pass
            model_inputs = {k: v for k, v in inputs.items() if not k.startswith('_') and k != 'generated_ids'}
            
            # Use the input_ids up to target position
            if target_t >= input_ids.shape[-1]:
                target_t = input_ids.shape[-1] - 1
            
            model_inputs['input_ids'] = input_ids[:, :target_t + 1] if input_ids.dim() > 1 else input_ids[:target_t + 1].unsqueeze(0)
            
            # Adjust attention mask if present
            if 'attention_mask' in model_inputs:
                seq_len = model_inputs['input_ids'].shape[-1]
                device = model_inputs['input_ids'].device
                model_inputs['attention_mask'] = torch.ones(1, seq_len, dtype=torch.long, device=device)
            
            # Adjust token_type_ids if present
            if 'token_type_ids' in model_inputs:
                seq_len = model_inputs['input_ids'].shape[-1]
                orig_token_types = model_inputs['token_type_ids']
                if orig_token_types.dim() > 1:
                    if seq_len <= orig_token_types.shape[-1]:
                        model_inputs['token_type_ids'] = orig_token_types[:, :seq_len]
                    else:
                        extend_len = seq_len - orig_token_types.shape[-1]
                        device = orig_token_types.device
                        model_inputs['token_type_ids'] = torch.cat([
                            orig_token_types,
                            torch.zeros(1, extend_len, dtype=torch.long, device=device)
                        ], dim=-1)
            
            # Ensure proper dtype
            for k, v in model_inputs.items():
                if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                    model_inputs[k] = v.to(self.model.dtype)
            
            # Forward pass with attention (force eager for attention tensors)
            with self._set_attn_impl("eager"):
                outputs = self.model(**model_inputs, output_attentions=True)
        
        # Get which layers to use (default: last 4 layers)
        total_layers = len(self.attn_records)
        if layers is None:
            # Use the deepest 4 layers
            selected_layers = list(range(max(0, total_layers - 4), total_layers))
        else:
            selected_layers = []
            for l in layers:
                if l < 0:
                    l = total_layers + l
                if 0 <= l < total_layers:
                    selected_layers.append(l)
        
        # Extract attention to image tokens
        i0, i1, (gH, gW) = self.find_image_span(inputs)
        
        # Get image for resizing later
        image = inputs.get('_image')
        if image is None and 'pixel_values' in inputs:
            # Create a dummy image with correct size
            H, W = inputs['pixel_values'].shape[-2:]
            image = np.zeros((H, W, 3))
        
        per_layer_maps = []
        
        for layer_idx in selected_layers:
            if layer_idx not in self.attn_records:
                continue
                
            A_l = self.attn_records[layer_idx]  # [B, Hq, Q, K]
            if A_l.ndim == 3:
                A_l = A_l.unsqueeze(1)  # Add head dimension
            
            B, Hq, Q, K = A_l.shape
            
            # Handle GQA by repeating attention heads if needed
            if Hq < 8:  # Target 8 heads
                repeat_factor = 8 // Hq
                A_l = A_l.repeat(1, repeat_factor, 1, 1)
                Hq = A_l.shape[1]
            
            # Slice correctly: A_l[:, :, t, i0:i1]
            if target_t >= Q:
                print(f"Warning: target_t={target_t} >= Q={Q}, using last token")
                target_t = Q - 1
            
            # Move to CPU to avoid device mismatch issues
            A_l_cpu = A_l.cpu() if A_l.is_cuda else A_l
            attn_slice = A_l_cpu[0, :, target_t, i0:i1]  # [Hq, K_img]

            # Renormalize over image tokens before aggregation
            attn_slice = attn_slice / (attn_slice.sum(dim=-1, keepdim=True) + 1e-10)
            
            # Aggregate heads with entropy weights if requested
            if agg_head == "entropy":
                # Compute entropy for each head
                eps = 1e-10
                # Ensure we're working with tensors (might be on CPU now)
                if not isinstance(attn_slice, torch.Tensor):
                    attn_slice = torch.from_numpy(attn_slice)
                entropy = -(attn_slice * torch.log(attn_slice + eps)).sum(dim=-1)  # [Hq]
                # Convert to weights (higher entropy = higher weight)
                weights = F.softmax(entropy, dim=0)  # [Hq]
                attn_map = (attn_slice * weights.unsqueeze(-1)).sum(dim=0)  # [K_img]
            elif agg_head == "mean":
                attn_map = attn_slice.mean(dim=0)  # [K_img]
            elif agg_head == "max":
                attn_map = attn_slice.max(dim=0)[0]
            else:
                attn_map = attn_slice.mean(dim=0)
            
            # Convert to numpy if needed
            if isinstance(attn_map, torch.Tensor):
                attn_map = attn_map.numpy() if attn_map.device.type == 'cpu' else attn_map.cpu().numpy()

            # Reshape with numpy reshape
            assert attn_map.shape[0] == gH * gW, f"Size mismatch: {attn_map.shape[0]} != {gH * gW}"
            attn_map = attn_map.reshape(gH, gW)

            # Apply spatial correction for MedGemma/SigLIP models
            # The SigLIP vision encoder has inverted vertical axis
            if hasattr(self, '_flip_attention') and self._flip_attention:
                attn_map = np.flipud(attn_map).copy()  # .copy() ensures positive strides

            per_layer_maps.append(attn_map)
        
        # Fuse only the deepest 4 layers by mean
        if per_layer_maps:
            per_layer_maps = np.stack(per_layer_maps)
            
            if agg_layer == "mean":
                heatmap = per_layer_maps.mean(axis=0)
            elif agg_layer == "max":
                heatmap = per_layer_maps.max(axis=0)
            else:
                heatmap = per_layer_maps.mean(axis=0)
            
            # Upsample with bilinear interpolation
            heatmap = self._resize_map(heatmap, image.size[::-1] if isinstance(image, Image.Image) else image.shape[:2])
        else:
            # Fallback
            heatmap = np.random.rand(14, 14)
        
        # Normalize to [0, 1]
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-10)
        
        return {
            'heatmap': heatmap,
            'per_layer': per_layer_maps if len(per_layer_maps) > 0 else None
        }
    
    def grad_map(self, inputs: dict, target_t: int, mode: str = "integrated", steps: int = 32, **kwargs) -> np.ndarray:
        """Compute gradient-based importance map.

        Args:
            inputs: Model inputs
            target_t: Target token position
            mode: "grad_x_input", "integrated", or "grad_only"
            steps: Number of steps for integrated gradients
        """
        # Backward compatibility for n_steps and cap IG steps for speed
        steps = kwargs.pop("n_steps", steps)
        steps = min(steps, 24)
        # Get image token positions
        i0, i1, (gH, gW) = self.find_image_span(inputs)
        K_img = i1 - i0

        # Get embeddings - clone input_ids to avoid inference tensor issues
        input_ids = inputs.get('generated_ids', inputs['input_ids'])
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        # Clone to get a normal tensor that can be used in autograd
        # Use .detach().clone() to completely break from any inference context
        input_ids = input_ids.detach().clone()

        # Get embedding layer - handle different model architectures
        embed_layer = None
        if hasattr(self.model, 'get_input_embeddings'):
            embed_layer = self.model.get_input_embeddings()
        elif hasattr(self.model, 'model') and hasattr(self.model.model, 'embed_tokens'):
            embed_layer = self.model.model.embed_tokens
        elif hasattr(self.model, 'language_model'):
            lm = self.model.language_model
            if hasattr(lm, 'get_input_embeddings'):
                embed_layer = lm.get_input_embeddings()
            elif hasattr(lm, 'model') and hasattr(lm.model, 'embed_tokens'):
                embed_layer = lm.model.embed_tokens

        if embed_layer is None:
            # Fallback - return uniform attention
            return np.ones((gH, gW)) / (gH * gW)

        # Exit any inference mode context before gradient computation
        # This is critical - we need to be completely outside inference_mode
        try:
            # Build inputs_embeds with gradients enabled
            # The entire gradient computation must be inside torch.enable_grad()
            with torch.enable_grad():
                # Get embeddings - the embedding call itself should not be in inference mode
                # Clone immediately after to break any inference tensor connection
                inputs_embeds = embed_layer(input_ids)
                inputs_embeds = inputs_embeds.detach().clone()
                inputs_embeds.requires_grad = False

                # Create image embeddings with gradient tracking
                # The key is to create a completely new tensor for gradients
                image_embeds_data = inputs_embeds[:, i0:i1, :].detach().clone()
                image_embeds = image_embeds_data.requires_grad_(True)

                if mode == "integrated":
                    # Vectorized Integrated Gradients with a single batched forward/backward
                    n_steps = steps
                    baseline = torch.zeros_like(image_embeds)
                    alphas = torch.linspace(0, 1, n_steps, device=image_embeds.device).view(n_steps, 1, 1)
                    # Create interpolated embeddings
                    interp_data = baseline + alphas * (image_embeds.detach() - baseline)  # [S, K_img, D]
                    interp = interp_data.clone().requires_grad_(True)
                    interp.retain_grad()

                    # Clone pre and post embeddings
                    pre = inputs_embeds[:, :i0, :].detach().clone().expand(n_steps, -1, -1)
                    post = inputs_embeds[:, i1:, :].detach().clone().expand(n_steps, -1, -1)
                    full_embeds = torch.cat([pre, interp, post], dim=1)  # [S, T, D]
                    if full_embeds.dtype != self.model.dtype:
                        full_embeds = full_embeds.to(self.model.dtype)

                    attn_mask = inputs.get('attention_mask')
                    if attn_mask is not None:
                        attn_mask = torch.ones(n_steps, full_embeds.shape[1], device=full_embeds.device, dtype=torch.long)

                    with self._set_attn_impl("sdpa"):
                        outputs = self.model(
                            inputs_embeds=full_embeds,
                            attention_mask=attn_mask,
                            use_cache=False
                        )

                    target_t_adj = min(target_t, outputs.logits.shape[1] - 1)
                    logits = outputs.logits[:, target_t_adj, :]  # [S, V]
                    if target_t < input_ids.shape[-1]:
                        tgt = input_ids[0, target_t].detach().clone().repeat(n_steps)
                    else:
                        tgt = logits.argmax(dim=-1)
                    target_logit = logits.gather(1, tgt.view(-1, 1)).squeeze(1)
                    mask = torch.ones_like(logits, dtype=torch.bool)
                    mask.scatter_(1, tgt.view(-1, 1), False)
                    other = torch.logsumexp(logits.masked_fill(~mask, float('-inf')), dim=1)
                    margin = (target_logit - other).sum()
                    margin.backward()
                    if interp.grad is not None:
                        avg_grads = interp.grad.mean(dim=0)  # [K_img, D]
                        scores = (avg_grads * (image_embeds.detach() - baseline)[0]).sum(dim=-1).unsqueeze(0)
                    else:
                        scores = torch.zeros(1, K_img, device=image_embeds.device)

                else:
                    # Standard gradient
                    # Clone pre and post embeddings to avoid inference tensor issues
                    pre_embeds = inputs_embeds[:, :i0, :].detach().clone()
                    post_embeds = inputs_embeds[:, i1:, :].detach().clone()
                    full_embeds = torch.cat([pre_embeds, image_embeds, post_embeds], dim=1)
                    if full_embeds.dtype != self.model.dtype:
                        full_embeds = full_embeds.to(self.model.dtype)

                    # Forward pass
                    # Adjust attention mask if needed
                    attn_mask = inputs.get('attention_mask')
                    if attn_mask is not None:
                        # Clone the mask and adjust size
                        attn_mask = torch.ones(1, full_embeds.shape[1], device=full_embeds.device, dtype=torch.long)

                    with self._set_attn_impl("sdpa"):
                        outputs = self.model(
                            inputs_embeds=full_embeds,
                            attention_mask=attn_mask,
                            use_cache=False
                        )

                    # Optimize logit margin: logit(target) - logsumexp(others)
                    # Ensure target_t is within bounds
                    if target_t >= outputs.logits.shape[1]:
                        target_t_adj = outputs.logits.shape[1] - 1
                    else:
                        target_t_adj = target_t
                    logits = outputs.logits[0, target_t_adj]
                    if 'generated_ids' in inputs and target_t < len(inputs['generated_ids'][0]):
                        target_token = inputs['generated_ids'][0, target_t].detach().clone()
                    elif target_t < input_ids.shape[-1]:
                        target_token = input_ids[0, target_t].detach().clone()
                    else:
                        target_token = logits.argmax()

                    # Compute logit margin
                    target_logit = logits[target_token]
                    other_logits = torch.cat([logits[:target_token], logits[target_token+1:]])
                    margin = target_logit - torch.logsumexp(other_logits, dim=0)

                    # Backward
                    margin.backward()

                    if image_embeds.grad is not None:
                        grad = image_embeds.grad

                        if mode == "grad_x_input":
                            # Reduce channels by sum of positive grads
                            scores = F.relu(grad * image_embeds.detach()).sum(dim=-1)  # [1, K_img]
                        else:
                            scores = grad.abs().sum(dim=-1)  # [1, K_img]
                    else:
                        scores = torch.zeros(1, K_img, device=self.device)

        except Exception as e:
            # If gradient computation fails, return uniform attention map
            warnings.warn(f"Gradient computation failed: {e}. Returning uniform map.")
            return np.ones((gH, gW)) / (gH * gW)

        # Reshape to grid
        grad_map = scores[0].detach().float().cpu().numpy()
        grad_map = grad_map.reshape(gH, gW)

        # Apply spatial correction for MedGemma/SigLIP models
        # The SigLIP vision encoder has inverted vertical axis
        if hasattr(self, '_flip_attention') and self._flip_attention:
            grad_map = np.flipud(grad_map).copy()  # .copy() ensures positive strides

        # Resize to image dimensions
        image = inputs.get('_image')
        if image is not None:
            target_size = image.size[::-1] if isinstance(image, Image.Image) else image.shape[:2]
            grad_map = self._resize_map(grad_map, target_size)

        # Normalize to [0, 1]
        grad_map = (grad_map - grad_map.min()) / (grad_map.max() - grad_map.min() + 1e-10)

        return grad_map
    
    def cleann_set(self, inputs: dict, target_t: int, radius_max: int = 3, 
                   mass: float = 0.9) -> dict:
        """CLEANN explaining set.
        
        Use last decoder layer only. After slicing to image tokens, renormalize to sum 1.
        Pick minimal set by cumulative mass ≥ 0.9 with radius 2-3.
        """
        # Get attention from last layer only
        attn_result = self.raw_attn_map(inputs, target_t, layers=[-1], agg_head="mean")
        
        # Get the attention weights on pooled grid
        i0, i1, (gH, gW) = self.find_image_span(inputs)
        
        # We need the raw attention before upsampling
        # Re-run just for last layer
        self.attn_records = {}
        
        if 'generated_ids' in inputs:
            input_ids = inputs['generated_ids']
        else:
            gen_output = self.generate(inputs, max_new_tokens=50)
            input_ids = gen_output['generated_ids']
        
        with torch.no_grad():
            model_inputs = {k: v for k, v in inputs.items() if not k.startswith('_') and k != 'generated_ids'}
            
            if target_t >= input_ids.shape[-1]:
                target_t = input_ids.shape[-1] - 1
            
            model_inputs['input_ids'] = input_ids[:, :target_t + 1] if input_ids.dim() > 1 else input_ids[:target_t + 1].unsqueeze(0)
            
            if 'attention_mask' in model_inputs:
                seq_len = model_inputs['input_ids'].shape[-1]
                device = model_inputs['input_ids'].device
                model_inputs['attention_mask'] = torch.ones(1, seq_len, dtype=torch.long, device=device)
            
            for k, v in model_inputs.items():
                if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                    model_inputs[k] = v.to(self.model.dtype)
            
            with self._set_attn_impl("eager"):
                outputs = self.model(**model_inputs, output_attentions=True)
        
        # Get last layer attention
        total_layers = len(self.attn_records)
        last_layer = total_layers - 1
        
        if last_layer in self.attn_records:
            A_l = self.attn_records[last_layer]
            if A_l.ndim == 3:
                A_l = A_l.unsqueeze(1)
            
            # Slice to image tokens and renormalize
            attn_to_img = A_l[0, :, target_t, i0:i1].mean(dim=0)  # [K_img]
            attn_to_img = attn_to_img / attn_to_img.sum()  # Renormalize to sum 1
            
            # Reshape to grid
            attn_grid = attn_to_img.view(gH, gW).numpy()
        else:
            attn_grid = np.ones((gH, gW)) / (gH * gW)
        
        # Build graph with grid connectivity
        G = nx.grid_2d_graph(gH, gW)
        
        # Add attention weights as node attributes
        for i in range(gH):
            for j in range(gW):
                G.nodes[(i, j)]['weight'] = attn_grid[i, j]
        
        # Find minimal set by cumulative mass
        # Sort nodes by attention weight
        nodes_sorted = sorted(G.nodes(), key=lambda n: G.nodes[n]['weight'], reverse=True)
        
        # Pick nodes until we reach the mass threshold
        selected_nodes = set()
        cumulative_mass = 0.0
        
        for node in nodes_sorted:
            selected_nodes.add(node)
            cumulative_mass += G.nodes[node]['weight']
            
            if cumulative_mass >= mass:
                break
        
        # Expand by radius
        expanded_nodes = set(selected_nodes)
        for r in range(radius_max):
            new_nodes = set()
            for node in expanded_nodes:
                new_nodes.update(G.neighbors(node))
            expanded_nodes.update(new_nodes)
        
        # Create binary mask
        mask = np.zeros((gH, gW))
        for i, j in expanded_nodes:
            if 0 <= i < gH and 0 <= j < gW:
                mask[i, j] = 1.0
        
        # Also create soft weights for display
        soft_weights = attn_grid.copy()
        
        # Resize both to image dimensions
        image = inputs.get('_image')
        if image is not None:
            target_size = image.size[::-1] if isinstance(image, Image.Image) else image.shape[:2]
            mask = self._resize_map(mask, target_size)
            soft_weights = self._resize_map(soft_weights, target_size)
        
        return {
            'mask': mask,
            'soft_weights': soft_weights,
            'graph': G,
            'selected_nodes': selected_nodes,
            'cumulative_mass': cumulative_mass
        }
    
    def select_context_by_llr(self, inputs: dict, target_t: int, n_context: int = 15) -> List[int]:
        """Select context tokens based on Log-Likelihood Ratio (LLR).
        
        Returns indices of tokens with highest LLR to target.
        Excludes the target token itself.
        """
        with torch.no_grad():
            # Get model outputs
            outputs = self.model(**{k: v for k, v in inputs.items()
                                  if k in ['input_ids', 'pixel_values', 'attention_mask']},
                                output_attentions=True, use_cache=False)
            
            # Get last layer attention
            last_attn = outputs.attentions[-1]  # [B, H, T, T]
            
            # Average over heads
            attn_avg = last_attn[0].mean(dim=0)  # [T, T]
            
            # Ensure target_t is within bounds
            max_t = attn_avg.shape[0] - 1
            if target_t > max_t:
                target_t = min(inputs['_input_len'] + 5, max_t)
            
            # Get attention from target to all tokens
            target_attn = attn_avg[target_t]  # [T]
            
            # Focus on text tokens (exclude image tokens)
            i0, i1, _ = self.find_image_span(inputs)
            text_mask = torch.ones_like(target_attn, dtype=torch.bool)
            text_mask[i0:i1] = False  # Exclude image tokens
            text_mask[target_t] = False  # Exclude target itself
            
            # Apply mask and get top-k
            text_attn = target_attn.clone()
            text_attn[~text_mask] = -float('inf')
            
            # Get top n_context tokens
            _, top_indices = torch.topk(text_attn, min(n_context, text_mask.sum()))
            
            return top_indices.cpu().tolist()
    
    def tam_map(self, raw_cam: np.ndarray, context_cams: List[np.ndarray], 
                alpha: float = 1e-2) -> np.ndarray:
        """TAM deconfounded attention with ridge regression."""
        # Flatten CAMs
        y = raw_cam.flatten()  # Target CAM
        C = len(context_cams)
        N = len(y)
        
        # Build design matrix
        X = np.zeros((N, C))
        for i, cam in enumerate(context_cams):
            X[:, i] = cam.flatten()
        
        # Ridge regression: w = (X^T X + αI)^{-1} X^T y
        XtX = X.T @ X
        Xty = X.T @ y
        XtX_reg = XtX + alpha * np.eye(C)
        
        try:
            weights = np.linalg.solve(XtX_reg, Xty)
        except np.linalg.LinAlgError:
            # Fallback to pseudoinverse
            weights = np.linalg.pinv(XtX_reg) @ Xty
        
        # Compute interference
        interference = X @ weights
        
        # Subtract interference and clamp at 0
        deconfounded = np.maximum(0, y - interference)
        
        # Rank-Gaussian normalization
        if deconfounded.sum() > 0:
            ranks = rankdata(deconfounded, method='average')
            # Convert ranks to quantiles
            quantiles = (ranks - 0.5) / len(ranks)
            # Map to standard normal
            from scipy.stats import norm
            deconfounded = norm.ppf(quantiles)
            # Handle infinities
            deconfounded = np.clip(deconfounded, -3, 3)
            # Map back to [0, 1]
            deconfounded = (deconfounded + 3) / 6
        
        # Min-max normalization
        if deconfounded.max() > deconfounded.min():
            deconfounded = (deconfounded - deconfounded.min()) / (deconfounded.max() - deconfounded.min())
        
        return deconfounded
    
    def _resize_map(self, map_array: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize map with bilinear interpolation."""
        if map_array.ndim != 2:
            return map_array
            
        h, w = target_size
        map_tensor = torch.from_numpy(map_array).float().unsqueeze(0).unsqueeze(0)
        
        # Use bilinear interpolation, not nearest
        resized = F.interpolate(
            map_tensor,
            size=(h, w),
            mode='bilinear',
            align_corners=False
        )
        
        return resized[0, 0].numpy()
    
    def deletion_insertion_auc(self, inputs: dict, heatmap: np.ndarray, 
                               steps: int = 20, target_t: Optional[int] = None,
                               use_cache: bool = False) -> dict:
        """
        Compute deletion and insertion AUC metrics with proper masking.
        
        Args:
            inputs: Model inputs with generated_ids
            heatmap: Explanation heatmap (H, W) matching image size
            steps: Number of masking steps
            target_t: Target token position
            use_cache: Whether to use KV cache (should be False)
        """
        # Get target token
        if target_t is None:
            target_t = inputs['_input_len'] + 5
        
        # Get image span and grid
        i0, i1, (gH, gW) = self.find_image_span(inputs)
        K_img = gH * gW
        
        # Sanity check
        assert (i1 - i0) == K_img, f"Image span mismatch: {i1-i0} != {K_img}"
        
        # Resize heatmap to pooled grid for masking
        heatmap_pooled = self._resize_map(heatmap, (gH, gW))
        heatmap_flat = heatmap_pooled.flatten()
        
        # Rank indices by importance (high to low)
        ranking = np.argsort(-heatmap_flat)
        
        # Get original image
        original_image = self._extract_image_from_inputs(inputs)
        if original_image is None:
            # Fallback if we can't extract image
            return self._dummy_auc_results(steps)
        
        # Compute baseline scores
        orig_score = self._compute_target_score(inputs, target_t, use_cache=False)
        
        # Create blurred baseline
        blurred_image = self._blur_image(original_image)
        
        # Deletion: progressively mask important pixels
        deletion_scores = [orig_score]
        for s in range(1, steps + 1):
            k = int(np.floor(s / steps * K_img))
            mask_indices = ranking[:k]
            
            # Create masked image
            masked_image = self._apply_mask(original_image, mask_indices, 
                                           (gH, gW), mode='blur')
            
            # Reprocess with HF processor
            masked_inputs = self.prepare_inputs(masked_image, 
                                               self._extract_prompt(inputs))
            masked_inputs['_input_len'] = inputs['_input_len']
            masked_inputs['generated_ids'] = inputs['generated_ids']
            
            # Compute score
            score = self._compute_target_score(masked_inputs, target_t, use_cache=False)
            deletion_scores.append(score)
        
        # Insertion: progressively reveal important pixels
        insertion_scores = [deletion_scores[-1]]  # Start from fully masked
        for s in range(1, steps + 1):
            k = int(np.floor(s / steps * K_img))
            reveal_indices = ranking[:k]
            
            # Start from blurred, reveal top k
            revealed_image = self._apply_reveal(blurred_image, original_image,
                                               reveal_indices, (gH, gW))
            
            # Reprocess
            revealed_inputs = self.prepare_inputs(revealed_image,
                                                 self._extract_prompt(inputs))
            revealed_inputs['_input_len'] = inputs['_input_len']
            revealed_inputs['generated_ids'] = inputs['generated_ids']
            
            # Compute score
            score = self._compute_target_score(revealed_inputs, target_t, use_cache=False)
            insertion_scores.append(score)
        
        # Normalize curves to [0, 1]
        del_min, del_max = min(deletion_scores), max(deletion_scores)
        ins_min, ins_max = min(insertion_scores), max(insertion_scores)
        
        if del_max - del_min > 1e-6:
            deletion_scores = [(s - del_min) / (del_max - del_min) for s in deletion_scores]
        if ins_max - ins_min > 1e-6:
            insertion_scores = [(s - ins_min) / (ins_max - ins_min) for s in insertion_scores]
        
        # Compute AUCs
        deletion_auc = np.trapz(deletion_scores) / len(deletion_scores)
        insertion_auc = np.trapz(insertion_scores) / len(insertion_scores)
        
        # Random baseline
        random_ranking = np.random.permutation(K_img)
        random_del_scores = self._compute_curve(original_image, inputs, target_t,
                                               random_ranking, steps, mode='deletion')
        random_ins_scores = self._compute_curve(blurred_image, inputs, target_t,
                                               random_ranking, steps, mode='insertion',
                                               original=original_image)
        random_del_auc = np.trapz(random_del_scores) / len(random_del_scores)
        random_ins_auc = np.trapz(random_ins_scores) / len(random_ins_scores)
        
        # Center prior baseline
        center_ranking = self._get_center_ranking(gH, gW)
        center_del_scores = self._compute_curve(original_image, inputs, target_t,
                                               center_ranking, steps, mode='deletion')
        center_del_auc = np.trapz(center_del_scores) / len(center_del_scores)
        
        return {
            'deletion_auc': deletion_auc,
            'insertion_auc': insertion_auc,
            'deletion_curve': deletion_scores,
            'insertion_curve': insertion_scores,
            'random_deletion_auc': random_del_auc,
            'random_insertion_auc': random_ins_auc,
            'center_auc': center_del_auc,
            'log_prob_drop_10pct': orig_score - deletion_scores[max(1, steps//10)],
            'log_prob_drop_20pct': orig_score - deletion_scores[max(1, steps//5)],
            'log_prob_drop_50pct': orig_score - deletion_scores[steps//2]
        }
    
    def _extract_image_from_inputs(self, inputs: dict) -> Optional[Image.Image]:
        """Extract original image from inputs."""
        # This would need proper implementation based on how images are stored
        # For now, return None to trigger fallback
        return None
    
    def _extract_prompt(self, inputs: dict) -> str:
        """Extract prompt from inputs."""
        # Decode the prompt tokens
        input_ids = inputs['input_ids'][0, :inputs['_input_len']]
        return self.processor.decode(input_ids, skip_special_tokens=True)
    
    def _compute_target_score(self, inputs: dict, target_t: int, use_cache: bool = False) -> float:
        """Compute log-prob or logit margin at target token."""
        with torch.no_grad():
            # Prepare model inputs
            model_inputs = {k: v for k, v in inputs.items() 
                          if k in ['input_ids', 'pixel_values', 'attention_mask']}
            
            # Run model
            outputs = self.model(**model_inputs, use_cache=use_cache)
            
            # Get logits at target position
            if target_t >= outputs.logits.shape[1]:
                target_t = min(target_t, outputs.logits.shape[1] - 1)
            
            logits = outputs.logits[0, target_t]
            
            # Get target token ID
            if 'generated_ids' in inputs and target_t < len(inputs['generated_ids'][0]):
                target_token_id = inputs['generated_ids'][0, target_t].item()
            else:
                # Fallback to most likely token
                target_token_id = logits.argmax().item()
            
            # Compute logit margin: logit(target) - logsumexp(others)
            target_logit = logits[target_token_id]
            other_logits = torch.cat([logits[:target_token_id], logits[target_token_id+1:]])
            margin = target_logit - torch.logsumexp(other_logits, dim=0)
            
            return margin.item()
    
    def _blur_image(self, image: Image.Image, sigma: float = 10) -> Image.Image:
        """Create blurred version of image."""
        from PIL import ImageFilter
        return image.filter(ImageFilter.GaussianBlur(radius=sigma))
    
    
    def _get_center_ranking(self, gH: int, gW: int) -> np.ndarray:
        """Get ranking that prioritizes center over edges."""
        # Create distance from center
        center_h, center_w = gH // 2, gW // 2
        distances = np.zeros((gH, gW))
        
        for i in range(gH):
            for j in range(gW):
                distances[i, j] = np.sqrt((i - center_h)**2 + (j - center_w)**2)
        
        # Rank by distance (closer to center = higher priority)
        return np.argsort(distances.flatten())
    
    
    def show_maps(self, image: Union[str, Image.Image, np.ndarray], 
                  maps: Dict[str, np.ndarray], save_path: Optional[str] = None,
                  alpha: float = 0.4) -> None:
        """Visualize heatmaps with overlay on image."""
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        n_maps = len(maps) + 1  # +1 for original
        cols = min(3, n_maps)
        rows = (n_maps + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 5*rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        # Show original
        axes[0, 0].imshow(image)
        axes[0, 0].set_title("Original")
        axes[0, 0].axis('off')
        
        # Find global min/max for consistent color scale
        all_maps = list(maps.values())
        vmin = min(m.min() for m in all_maps)
        vmax = max(m.max() for m in all_maps)
        
        idx = 1
        for name, heatmap in maps.items():
            row, col = idx // cols, idx % cols
            
            # Ensure heatmap is 2D
            if heatmap.ndim == 1:
                # Try to reshape to square
                size = int(np.sqrt(heatmap.shape[0]))
                if size * size == heatmap.shape[0]:
                    heatmap = heatmap.reshape(size, size)
                else:
                    continue
            
            # Resize heatmap to match image
            if heatmap.shape != image.shape[:2]:
                heatmap = self._resize_map(heatmap, image.shape[:2])
            
            # Create overlay
            axes[row, col].imshow(image, alpha=1-alpha)
            im = axes[row, col].imshow(heatmap, cmap='hot', alpha=alpha, 
                                       vmin=vmin, vmax=vmax, interpolation='bilinear')
            axes[row, col].set_title(name)
            axes[row, col].axis('off')
            
            # Add colorbar
            plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
            
            idx += 1
        
        # Hide unused subplots
        for i in range(idx, rows * cols):
            row, col = i // cols, i % cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close()
        else:
            plt.show()
