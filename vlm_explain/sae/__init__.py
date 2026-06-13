"""Sparse Autoencoder analysis for MedGemma activations.

This module provides tools for applying GemmaScope 2 SAEs to
MedGemma 4B hidden activations for interpretability analysis.

Key functions:
- load_gemmascope2_sae: Load SAE from HuggingFace or local path
- ActivationCapturer: Extract hidden activations from MedGemma
- compute_sae_metrics: Compute reconstruction quality metrics (FVU, L0, L2)
- test_reconstruction_preserves_behavior: Verify SAE reconstruction preserves logits
- compute_feature_deltas: Analyze feature differences between prompts
"""

from .gemmascope2 import JumpReLUSAE, load_gemmascope2_sae
from .activations import (
    ActivationCapturer,
    compute_sae_metrics,
    run_sae_on_batch,
    test_reconstruction_preserves_behavior,
    compute_feature_deltas,
)

__all__ = [
    "JumpReLUSAE",
    "load_gemmascope2_sae",
    "ActivationCapturer",
    "compute_sae_metrics",
    "run_sae_on_batch",
    "test_reconstruction_preserves_behavior",
    "compute_feature_deltas",
]
