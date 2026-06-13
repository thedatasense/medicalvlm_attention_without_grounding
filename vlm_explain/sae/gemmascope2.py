"""GemmaScope 2 Sparse Autoencoder module.

Provides JumpReLU SAE class and loader for GemmaScope 2 SAEs.
Supports loading from HuggingFace or local paths.

GemmaScope 2 repositories for Gemma 3 models:
- google/gemma-scope-2-4b-it  (for MedGemma 4B / Gemma 3 4B IT)
- google/gemma-scope-2-12b-it (for Gemma 3 12B IT)
- google/gemma-scope-2-27b-it (for Gemma 3 27B IT)

Hookpoint folders:
- resid_post, attn_out, mlp_out: SAEs at 4 depth points (25%, 50%, 65%, 85%)
  For 34-layer model: layers 9, 17, 22, 29
- resid_post_all, attn_out_all, mlp_out_all: SAEs for every layer

L0 target ranges (features activated per token):
- small: 10-20 (sparse, easier to interpret)
- medium: 30-60 (balanced, recommended for most tasks)
- big: 60-150 (dense, more features but noisier)

SAE ID format: "layer_{layer}_width_{width}_l0_{l0_target}"
"""

import json
from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn

# MedGemma 4B (Gemma 3 4B architecture) hidden dimension
# Note: Gemma 3 4B uses 2560, not 2048
MEDGEMMA_4B_HIDDEN_DIM = 2560

# Width string to int mapping
# Note: GemmaScope 2 uses 65k and 262k, not 64k and 256k
WIDTH_MAP = {
    "16k": 16384,
    "65k": 65536,
    "64k": 65536,   # Alias for compatibility
    "262k": 262144,
    "256k": 262144,  # Alias for compatibility
    "1m": 1048576,
}


class JumpReLUSAE(nn.Module):
    """JumpReLU Sparse Autoencoder for GemmaScope 2.

    Architecture:
        encode: x -> (x @ W_enc + b_enc) * ((x @ W_enc + b_enc) > threshold)
        decode: f -> f @ W_dec + b_dec

    The JumpReLU activation zeros out pre-activations below learned thresholds,
    producing sparse feature activations.
    """

    def __init__(
        self,
        d_model: int,
        d_sae: int,
        dtype: torch.dtype = torch.float32,
        device: Union[str, torch.device] = "cpu",
    ):
        """Initialize SAE with given dimensions.

        Args:
            d_model: Model hidden dimension (2048 for MedGemma 4B)
            d_sae: SAE feature dimension (e.g., 16384 for 16k width)
            dtype: Weight dtype
            device: Target device
        """
        super().__init__()
        self.d_model = d_model
        self.d_sae = d_sae

        # Encoder: [d_model, d_sae]
        self.W_enc = nn.Parameter(torch.zeros(d_model, d_sae, dtype=dtype, device=device))
        self.b_enc = nn.Parameter(torch.zeros(d_sae, dtype=dtype, device=device))

        # Decoder: [d_sae, d_model]
        self.W_dec = nn.Parameter(torch.zeros(d_sae, d_model, dtype=dtype, device=device))
        self.b_dec = nn.Parameter(torch.zeros(d_model, dtype=dtype, device=device))

        # JumpReLU thresholds: [d_sae]
        self.threshold = nn.Parameter(torch.zeros(d_sae, dtype=dtype, device=device))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode activations to sparse features using JumpReLU.

        Args:
            x: Input activations [..., d_model]

        Returns:
            Sparse feature activations [..., d_sae]
        """
        # Ensure input matches weight dtype
        x = x.to(self.W_enc.dtype)

        # Pre-activation: x @ W_enc + b_enc
        pre_act = torch.matmul(x, self.W_enc) + self.b_enc

        # JumpReLU: zero out values below threshold
        # This creates sparse activations
        features = pre_act * (pre_act > self.threshold).to(pre_act.dtype)

        return features

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        """Decode sparse features back to activations.

        Args:
            f: Feature activations [..., d_sae]

        Returns:
            Reconstructed activations [..., d_model]
        """
        # Ensure features match weight dtype
        f = f.to(self.W_dec.dtype)
        return torch.matmul(f, self.W_dec) + self.b_dec

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full forward pass: encode then decode.

        Args:
            x: Input activations [..., d_model]

        Returns:
            Tuple of (reconstructed activations, sparse features)
        """
        features = self.encode(x)
        x_hat = self.decode(features)
        return x_hat, features

    @classmethod
    def from_pretrained(
        cls,
        path: str,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> "JumpReLUSAE":
        """Load SAE weights from a local directory.

        Expects directory to contain:
        - params.safetensors or params.npz with weights
        - config.json with architecture info (optional)

        Args:
            path: Path to directory containing SAE weights
            device: Target device
            dtype: Target dtype

        Returns:
            Loaded JumpReLUSAE instance
        """
        path = Path(path)

        # Try to load config
        config_path = path / "config.json"
        if config_path.exists():
            with open(config_path) as f:
                config = json.load(f)
            d_model = config.get("d_in", config.get("d_model", MEDGEMMA_4B_HIDDEN_DIM))
            d_sae = config.get("d_sae", config.get("dict_size", 16384))
        else:
            d_model = MEDGEMMA_4B_HIDDEN_DIM
            d_sae = None  # Will infer from weights

        # Try safetensors first
        safetensors_path = path / "params.safetensors"
        npz_path = path / "params.npz"

        if safetensors_path.exists():
            from safetensors.torch import load_file
            weights = load_file(str(safetensors_path), device=str(device))
        elif npz_path.exists():
            import numpy as np
            npz_data = np.load(str(npz_path))
            weights = {k: torch.from_numpy(v).to(device) for k, v in npz_data.items()}
        else:
            raise FileNotFoundError(
                f"No params.safetensors or params.npz found in {path}"
            )

        # Map weight names (handle different naming conventions)
        # GemmaScope 2 uses lowercase: w_enc, w_dec, b_enc, b_dec, threshold
        weight_map = {
            "W_enc": ["w_enc", "W_enc", "encoder.weight"],
            "b_enc": ["b_enc", "encoder.bias"],
            "W_dec": ["w_dec", "W_dec", "decoder.weight"],
            "b_dec": ["b_dec", "decoder.bias"],
            "threshold": ["threshold", "thresholds", "log_thresholds"],
        }

        def find_weight(names):
            for name in names:
                if name in weights:
                    return weights[name]
            return None

        W_enc = find_weight(weight_map["W_enc"])
        b_enc = find_weight(weight_map["b_enc"])
        W_dec = find_weight(weight_map["W_dec"])
        b_dec = find_weight(weight_map["b_dec"])
        threshold = find_weight(weight_map["threshold"])

        if W_enc is None:
            raise ValueError(f"Could not find encoder weights in {path}. Available keys: {list(weights.keys())}")

        # GemmaScope 2 weight shapes:
        # w_enc: [d_model, d_sae] = [2560, 16384]
        # w_dec: [d_sae, d_model] = [16384, 2560]
        # Determine dimensions from weights
        if W_enc.shape[0] < W_enc.shape[1]:
            # Shape is [d_model, d_sae] - correct orientation
            d_model = W_enc.shape[0]
            d_sae = W_enc.shape[1]
        else:
            # Shape is [d_sae, d_model], need to transpose
            W_enc = W_enc.T
            d_model = W_enc.shape[0]
            d_sae = W_enc.shape[1]

        # Handle decoder weight shape - should be [d_sae, d_model]
        if W_dec is not None:
            if W_dec.shape[0] != d_sae:
                W_dec = W_dec.T

        # Handle log thresholds (some SAEs store log of threshold)
        if threshold is not None:
            # Check if stored as log threshold by looking at typical values
            # Log thresholds would typically be negative, actual thresholds positive
            if threshold.mean() < 0:
                threshold = torch.exp(threshold)

        # Create SAE instance
        sae = cls(d_model=d_model, d_sae=d_sae, dtype=dtype, device=device)

        # Load weights
        with torch.no_grad():
            sae.W_enc.copy_(W_enc.to(dtype))
            if b_enc is not None:
                sae.b_enc.copy_(b_enc.to(dtype))
            if W_dec is not None:
                sae.W_dec.copy_(W_dec.to(dtype))
            if b_dec is not None:
                sae.b_dec.copy_(b_dec.to(dtype))
            if threshold is not None:
                sae.threshold.copy_(threshold.to(dtype))

        return sae


def load_gemmascope2_sae(
    sae_source: str,
    hookpoint: str,
    layer: int,
    width: str = "16k",
    l0_target: str = "medium",
    dtype: torch.dtype = torch.bfloat16,
    device: Union[str, torch.device] = "cuda",
) -> JumpReLUSAE:
    """Load a GemmaScope 2 SAE from local path or HuggingFace.

    Args:
        sae_source: HuggingFace repo ID (e.g., "google/gemma-scope-2b-pt-res")
                    or local directory path
        hookpoint: Activation hookpoint - "resid_post", "mlp", or "att"
        layer: Layer index (0-indexed)
        width: SAE width - "16k", "64k", "256k", or "1m"
        l0_target: Target sparsity - "small", "medium", or "large"
        dtype: Weight dtype
        device: Target device

    Returns:
        Loaded JumpReLUSAE instance

    Raises:
        ValueError: If hookpoint/layer/width combination not available
        FileNotFoundError: If SAE weights not found
    """
    # Validate hookpoint
    valid_hookpoints = ["resid_post", "mlp", "att"]
    if hookpoint not in valid_hookpoints:
        raise ValueError(f"hookpoint must be one of {valid_hookpoints}, got {hookpoint}")

    # Validate width
    if width not in WIDTH_MAP:
        raise ValueError(f"width must be one of {list(WIDTH_MAP.keys())}, got {width}")

    sae_source = Path(sae_source) if not sae_source.startswith(("google/", "hf://")) else sae_source

    # Try SAELens first (if installed)
    try:
        return _load_via_saelens(sae_source, hookpoint, layer, width, l0_target, dtype, device)
    except ImportError:
        pass
    except Exception as e:
        print(f"SAELens loading failed: {e}, trying direct loading...")

    # Try direct HuggingFace download
    if isinstance(sae_source, str) and "/" in sae_source:
        return _load_from_huggingface(sae_source, hookpoint, layer, width, l0_target, dtype, device)

    # Try local path
    if isinstance(sae_source, Path) or Path(sae_source).exists():
        return _load_from_local(Path(sae_source), hookpoint, layer, width, l0_target, dtype, device)

    raise FileNotFoundError(
        f"Could not load SAE from {sae_source}. "
        f"Provide a valid HuggingFace repo ID or local path."
    )


def _load_via_saelens(
    sae_source: str,
    hookpoint: str,
    layer: int,
    width: str,
    l0_target: str,
    dtype: torch.dtype,
    device: Union[str, torch.device],
) -> JumpReLUSAE:
    """Load SAE using SAELens library."""
    from sae_lens import SAE

    # Construct release name based on GemmaScope 2 naming convention
    # Format: "gemma-scope-2-4b-it-resid_post" or sae_source if already formatted
    if sae_source.startswith("gemma-scope-2"):
        # Already a release name like "gemma-scope-2-4b-it-resid_post"
        release = sae_source
    elif "/" in sae_source:
        # HuggingFace repo like "google/gemma-scope-2-4b-it"
        # Extract model name and append hookpoint
        model_part = sae_source.split("/")[-1]  # "gemma-scope-2-4b-it"
        release = f"{model_part}-{hookpoint}"
    else:
        release = sae_source

    # SAE ID format: "layer_{layer}_width_{width}_l0_{l0_target}"
    sae_id = f"layer_{layer}_width_{width}_l0_{l0_target}"

    sae_obj, cfg, _ = SAE.from_pretrained(
        release=release,
        sae_id=sae_id,
        device=str(device),
    )

    # Convert to our JumpReLUSAE format
    d_model = cfg.d_in
    d_sae = cfg.d_sae

    # Validate dimensions for MedGemma 4B
    if d_model != MEDGEMMA_4B_HIDDEN_DIM:
        print(
            f"Warning: SAE d_model={d_model} differs from MedGemma 4B hidden_dim={MEDGEMMA_4B_HIDDEN_DIM}. "
            f"This may indicate architecture mismatch."
        )

    sae = JumpReLUSAE(d_model=d_model, d_sae=d_sae, dtype=dtype, device=device)

    with torch.no_grad():
        sae.W_enc.copy_(sae_obj.W_enc.to(dtype))
        sae.b_enc.copy_(sae_obj.b_enc.to(dtype))
        sae.W_dec.copy_(sae_obj.W_dec.to(dtype))
        sae.b_dec.copy_(sae_obj.b_dec.to(dtype))
        if hasattr(sae_obj, "threshold"):
            sae.threshold.copy_(sae_obj.threshold.to(dtype))

    return sae


def _load_from_huggingface(
    repo_id: str,
    hookpoint: str,
    layer: int,
    width: str,
    l0_target: str,
    dtype: torch.dtype,
    device: Union[str, torch.device],
) -> JumpReLUSAE:
    """Load SAE directly from HuggingFace.

    GemmaScope 2 structure:
        {hookpoint}/layer_{layer}_width_{width}_l0_{l0_target}/

    Available hookpoints:
        Subset (4 depth points - layers 9, 17, 22, 29 for 34-layer model):
            resid_post, mlp_out, attn_out
        Full (all layers):
            resid_post_all, mlp_out_all, attn_out_all

    Available widths: 16k, 65k, 262k, 1m
    Available l0_targets: small, medium, big
    """
    from huggingface_hub import hf_hub_download

    # Map hookpoint names to HuggingFace folder names
    # Support both subset (4 layers) and _all (every layer) variants
    hookpoint_map = {
        # Subset variants (4 depth points)
        "resid_post": "resid_post",
        "mlp": "mlp_out",
        "mlp_out": "mlp_out",
        "att": "attn_out",
        "attn_out": "attn_out",
        # Full layer variants
        "resid_post_all": "resid_post_all",
        "mlp_all": "mlp_out_all",
        "mlp_out_all": "mlp_out_all",
        "att_all": "attn_out_all",
        "attn_out_all": "attn_out_all",
    }
    hf_hookpoint = hookpoint_map.get(hookpoint, hookpoint)

    # Map l0_target names (large -> big for GemmaScope 2)
    l0_map = {"large": "big", "small": "small", "medium": "medium", "big": "big"}
    hf_l0 = l0_map.get(l0_target, l0_target)

    # Map width names (64k -> 65k, 256k -> 262k for GemmaScope 2)
    width_map = {"64k": "65k", "256k": "262k"}
    hf_width = width_map.get(width, width)

    # GemmaScope 2 folder structure: {hookpoint}/layer_{layer}_width_{width}_l0_{l0}/
    subfolder = f"{hf_hookpoint}/layer_{layer}_width_{hf_width}_l0_{hf_l0}"

    # Try different file names
    filenames = ["params.safetensors", "sae_weights.safetensors", "model.safetensors"]

    local_path = None
    for filename in filenames:
        try:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                subfolder=subfolder,
            )
            break
        except Exception:
            continue

    if local_path is None:
        # List available options for helpful error message
        raise FileNotFoundError(
            f"Could not find SAE weights in {repo_id}/{subfolder}/\n"
            f"Tried filenames: {filenames}\n"
            f"Available layers for 4B model: 9, 17, 22, 29\n"
            f"Available widths: 16k, 65k, 262k, 1m\n"
            f"Available l0_targets: small, medium, big"
        )

    local_dir = Path(local_path).parent

    # Try to get config
    try:
        hf_hub_download(
            repo_id=repo_id,
            filename="cfg.json",
            subfolder=subfolder,
        )
    except Exception:
        try:
            hf_hub_download(
                repo_id=repo_id,
                filename="config.json",
                subfolder=subfolder,
            )
        except Exception:
            pass

    return JumpReLUSAE.from_pretrained(local_dir, device=device, dtype=dtype)


def _load_from_local(
    base_path: Path,
    hookpoint: str,
    layer: int,
    width: str,
    l0_target: str,
    dtype: torch.dtype,
    device: Union[str, torch.device],
) -> JumpReLUSAE:
    """Load SAE from local directory."""
    # Try common directory patterns
    patterns = [
        base_path / f"layer_{layer}" / f"width_{width}" / f"average_l0_{l0_target}",
        base_path / f"layer_{layer}" / f"width_{width}" / l0_target,
        base_path / hookpoint / f"layer_{layer}" / f"{width}_{l0_target}",
        base_path / f"layer_{layer}",
        base_path,  # Direct path
    ]

    for path in patterns:
        if path.exists():
            params_file = path / "params.safetensors"
            npz_file = path / "params.npz"
            if params_file.exists() or npz_file.exists():
                return JumpReLUSAE.from_pretrained(path, device=device, dtype=dtype)

    raise FileNotFoundError(
        f"Could not find SAE weights in {base_path} for layer={layer}, "
        f"hookpoint={hookpoint}, width={width}, l0_target={l0_target}"
    )
