import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Optional, Dict, List, Tuple, Any, Union
from contextlib import contextmanager

from vlm_explain.explainer import VLMExplainer


class LLaVARadExplainer(VLMExplainer):
    """VLM Explainer for LLaVA-RAD model.

    LLaVA-RAD uses:
    - CLIP ViT-L/14 vision encoder
    - Vicuna-7B language model
    - Simple linear projection between vision and language
    """

    def __init__(self, model, tokenizer, image_processor, device=None, dtype=None):
        """Initialize LLaVA-RAD explainer.

        Args:
            model: LLaVA model
            tokenizer: Tokenizer
            image_processor: Image processor for LLaVA
            device: Device to use
            dtype: Data type (default: float16)
        """
        # LLaVA-RAD doesn't use the same processor interface
        # We'll create a minimal processor-like object
        class ProcessorWrapper:
            def __init__(self, tokenizer, image_processor):
                self.tokenizer = tokenizer
                self.image_processor = image_processor

            def __call__(self, text=None, images=None, return_tensors="pt"):
                results = {}
                if text is not None:
                    results.update(self.tokenizer(text, return_tensors=return_tensors))
                if images is not None:
                    # Process image
                    if not isinstance(images, list):
                        images = [images]
                    results['pixel_values'] = self.image_processor.preprocess(
                        images[0], return_tensors=return_tensors
                    )['pixel_values']
                return results

        processor = ProcessorWrapper(tokenizer, image_processor)

        # Initialize parent with bfloat16 (LLaVA-RAD uses half precision)
        super().__init__(model, processor, device, dtype or torch.float16)

        self.tokenizer = tokenizer
        self.image_processor = image_processor

    def prepare_inputs(self, image: Union[str, Image.Image], prompt: str,
                       add_instruction: bool = True) -> dict:
        """Prepare inputs for LLaVA-RAD.

        Args:
            image: Image path or PIL Image
            prompt: Question/prompt text
            add_instruction: Whether to add instruction prefix

        Returns:
            Dictionary with model inputs
        """
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')

        # LLaVA-RAD uses simple USER/ASSISTANT format
        # Format: <image>\n{prompt}\n
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token

        # Add image token to query
        query = f"<image>\n{prompt}\n"

        # Use v1 conversation template (standard for LLaVA-RAD)
        conv = conv_templates["v1"].copy()
        conv.append_message(conv.roles[0], query)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        # Process image
        image_tensor = self.image_processor.preprocess(
            image, return_tensors='pt'
        )['pixel_values'][0].half().unsqueeze(0).to(self.device)

        # Tokenize with image tokens
        input_ids = tokenizer_image_token(
            prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt'
        ).unsqueeze(0).to(self.device)

        # Store metadata
        inputs = {
            'pixel_values': image_tensor,
            'input_ids': input_ids,
            'attention_mask': torch.ones_like(input_ids),
            '_image': image,
            '_prompt': prompt
        }

        return inputs

    def find_image_span(self, inputs: dict) -> Tuple[int, int, Tuple[int, int]]:
        """Find image token span in LLaVA-RAD.

        LLaVA-RAD uses CLIP ViT-L/14:
        - Patch size: 14x14
        - Image size: 224x224 (default)
        - Grid: 16x16 = 256 tokens
        """
        from llava.constants import IMAGE_TOKEN_INDEX

        # Get image dimensions
        if 'pixel_values' in inputs:
            B, C, H, W = inputs['pixel_values'].shape
        else:
            H, W = 224, 224

        # CLIP ViT-L/14 parameters
        patch_size = 14

        # Compute grid dimensions (no pooling in LLaVA-RAD)
        gH = H // patch_size  # e.g., 224/14 = 16
        gW = W // patch_size  # e.g., 224/14 = 16
        K_img = gH * gW  # Total image tokens = 256

        # Find image token positions in sequence
        if 'input_ids' in inputs:
            input_ids = inputs['input_ids'][0] if inputs['input_ids'].ndim > 1 else inputs['input_ids']

            # Look for image tokens (IMAGE_TOKEN_INDEX = -200)
            image_positions = (input_ids == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]

            if len(image_positions) > 0:
                start = image_positions[0].item()
                end = start + K_img

                return (start, end, (gH, gW))

        # Fallback
        return (0, K_img, (gH, gW))

    def _setup_hooks(self):
        """Setup attention hooks for LLaVA-RAD."""
        self._clear_hooks()

        def make_attn_hook(layer_idx):
            def hook(module, input, output):
                # LLaVA returns (attn_output, attn_weights) from self_attn
                if isinstance(output, tuple) and len(output) > 1:
                    attn_probs = output[1]
                    if attn_probs is not None:
                        self.attn_records[layer_idx] = attn_probs.detach().float().cpu()
            return hook

        # Find Vicuna's decoder layers
        model_to_hook = self.model
        if hasattr(self.model, 'model'):
            model_to_hook = self.model.model

        # LLaVA structure: model.layers (Vicuna layers)
        if hasattr(model_to_hook, 'layers'):
            layers = model_to_hook.layers
            for idx, layer in enumerate(layers):
                if hasattr(layer, 'self_attn'):
                    hook = layer.self_attn.register_forward_hook(make_attn_hook(idx))
                    self.hooks.append(hook)

    @contextmanager
    def _set_attn_impl(self, mode: str):
        """Context manager for attention implementation mode.

        LLaVA-RAD may not support sdpa, so we keep it simple.
        """
        # LLaVA-RAD doesn't have config._attn_implementation
        # Just pass through
        yield

    def generate(self, inputs: dict, max_new_tokens: int = 64, **kwargs) -> dict:
        """Generate with LLaVA-RAD."""
        from llava.mm_utils import KeywordsStoppingCriteria

        self.attn_records = {}

        # Setup stopping criteria
        stopping_criteria = KeywordsStoppingCriteria(["</s>"], self.tokenizer, inputs['input_ids'])

        with torch.inference_mode():
            output_ids = self.model.generate(
                inputs['input_ids'],
                images=inputs['pixel_values'],
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
                output_attentions=kwargs.get('output_attentions', True),
                return_dict_in_generate=kwargs.get('return_dict_in_generate', True),
            )

        return {
            'generated_ids': output_ids if not hasattr(output_ids, 'sequences') else output_ids.sequences,
            'outputs': output_ids
        }

    def _score_margin_step1(self, pixel_values: torch.Tensor, input_ids: torch.Tensor,
                             attention_mask: torch.Tensor, yes_id: int, no_id: int) -> torch.Tensor:
        """Compute decision margin for yes/no questions in LLaVA-RAD.

        Returns tensor of shape [B] with margin = z(yes) - z(no).
        For medical VQA, we typically want to maximize "yes" probability.
        """
        # Ensure batch dims match
        B = pixel_values.shape[0]
        if input_ids.shape[0] != B:
            input_ids = input_ids.expand(B, -1)
        if attention_mask is not None and attention_mask.shape[0] != B:
            attention_mask = attention_mask.expand(B, -1)

        self.model.eval()
        with torch.inference_mode():
            out = self.model(
                input_ids=input_ids,
                images=pixel_values,
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )
            # Get logits at last position
            logits = out.logits[:, -1, :]
            return logits[:, yes_id] - logits[:, no_id]

    def decode_tokens(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def get_yes_no_tokens(self) -> Tuple[int, int]:
        """Get token IDs for 'Yes' and 'No'."""
        yes_id = self.tokenizer.encode("Yes", add_special_tokens=False)[0]
        no_id = self.tokenizer.encode("No", add_special_tokens=False)[0]
        return yes_id, no_id


def load_llavarad_explainer(
    device: str = "cuda",
    dtype: torch.dtype = torch.float16
) -> LLaVARadExplainer:
    """Load LLaVA-RAD model and create explainer.

    Args:
        device: Device to use
        dtype: Data type (float16 recommended for LLaVA-RAD)

    Returns:
        LLaVARadExplainer instance
    """
    import sys
    import os

    # Add project root to path if needed
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

    from model_ext.model_backends import llavarad_backend

    print(f"Loading LLaVA-RAD model")
    print(f"  Device: {device}, Dtype: {dtype}")

    backend_state = llavarad_backend.load_backend(
        device=device,
        dtype=dtype
    )

    explainer = LLaVARadExplainer(
        model=backend_state['model'],
        tokenizer=backend_state['tokenizer'],
        image_processor=backend_state['image_processor'],
        device=device,
        dtype=dtype
    )

    return explainer
