"""VLM Explainability Framework for Medical Imaging.

This module provides explainability tools for Vision-Language Models,
with support for MedGemma-4B and LLaVA-RAD.

Key features:
- DEX-AR style gradient-based attention visualization
- Loosened attention (0-1 normalization instead of softmax)
- Multiple explanation methods: attention maps, integrated gradients, CLEANN
- Deletion/insertion AUC metrics for faithfulness evaluation
- Sparse Autoencoder (SAE) analysis via GemmaScope 2
"""

from .explainer import VLMExplainer
from .llavarad_explainer import LLaVARadExplainer, load_llavarad_explainer
from .medgemma_explainer import MedGemmaExplainer, load_medgemma_explainer

# SAE submodule
from . import sae

# Winsor-CAM
from .winsor_cam import winsor_cam, WinsorCAMResult

__version__ = "1.2.0"
__all__ = [
    "VLMExplainer",
    "LLaVARadExplainer",
    "MedGemmaExplainer",
    "load_medgemma_explainer",
    "load_llavarad_explainer",
    "sae",
    "winsor_cam",
    "WinsorCAMResult",
]
