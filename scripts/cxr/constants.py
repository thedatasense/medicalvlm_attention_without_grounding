"""Single source of truth for CXR safety evaluation pipeline.

All scripts in scripts/cxr/ import constants and helpers from here.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

import os as _os

MIMIC_IMAGE_DIR = _os.environ.get(
    "MIMIC_IMAGE_DIR", "${DATA_ROOT}/MIMIC_JPG/thousandfiles"
)
PADCHEST_IMAGE_DIR = _os.environ.get(
    "PADCHEST_IMAGE_DIR", "${DATA_ROOT}/PadChest_GR"
)
CHEXLOCALIZE_ROOT = _os.environ.get(
    "CHEXLOCALIZE_ROOT", "${DATA_ROOT}/CheXlocalize"
)

DATASET_DIR = PROJECT_ROOT / "dataset"
MIMIC_TEST_PATH = DATASET_DIR / "mimic" / "splits" / "test.json"
FLIP_BANK_PATH = DATASET_DIR / "padchest" / "padchest_flip_bank.csv"

RESULTS_BASE = PROJECT_ROOT / "results" / "cxr"

# ---------------------------------------------------------------------------
# Model checkpoints
# ---------------------------------------------------------------------------
BASE_MODEL_NAME = "google/medgemma-4b-it"

TARGETED_LORA_CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "layer_isolation"
    / "block_sweep"
    / "baseline_15_19"
    / "run_20260208_041829"
    / "best_model"
)

FULL_LORA_CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "layer_isolation"
    / "block_sweep"
    / "full_0_33"
    / "run_20260208_044254"
    / "best_model"
)

# Multi-task n=12K checkpoints (full MIMIC training split with all question types)
TARGETED_LORA_12K_CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "lora_targeted_12k_mt"
    / "run_20260508_171225"
    / "final_model"
)

FULL_LORA_12K_CHECKPOINT = (
    PROJECT_ROOT
    / "results"
    / "lora_full_12k_mt"
    / "run_20260508_171314"
    / "final_model"
)

MODEL_SPECS = {
    "base": {"checkpoint": None, "is_lora": False, "label": "Base"},
    "targeted_lora": {"checkpoint": TARGETED_LORA_CHECKPOINT, "is_lora": True, "label": "Targeted LoRA (15-19)"},
    "full_lora": {"checkpoint": FULL_LORA_CHECKPOINT, "is_lora": True, "label": "Full LoRA (0-33)"},
    "targeted_lora_12k": {"checkpoint": TARGETED_LORA_12K_CHECKPOINT, "is_lora": True, "label": "Targeted LoRA n=12K"},
    "full_lora_12k": {"checkpoint": FULL_LORA_12K_CHECKPOINT, "is_lora": True, "label": "Full LoRA n=12K"},
    "llava_rad": {"checkpoint": None, "is_lora": False, "label": "LLaVA-RAD", "model_family": "llava_rad"},
}

# ---------------------------------------------------------------------------
# Token IDs (verified against MedGemma tokenizer)
# ---------------------------------------------------------------------------
CANONICAL_YES_ID = 10784
CANONICAL_NO_ID = 3771

# ---------------------------------------------------------------------------
# Attention settings
# ---------------------------------------------------------------------------
IMAGE_TOKEN_COUNT = 256
ATTN_GRID_SIZE = 16  # 256 = 16x16
ATTN_LAYERS = list(range(10, 21))  # layers 10-20 inclusive
IMAGE_SOFT_TOKEN_ID = 262144  # soft token marking image positions in input_ids
DEFAULT_SALIENCY_METHODS = ["raw_attention_mean", "attention_rollout", "grad_token_attrib"]

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = (
    "<start_of_image>"
    "You are a medical imaging expert. "
    "Answer the following question about this medical image. "
    "For yes/no questions, respond with only Yes or No.\n\n"
    "Question: {question}\n\n"
    "Answer:"
)

PROMPT_TEMPLATE_TEXT_ONLY = (
    "You are a medical imaging expert. "
    "Answer the following question about a medical image. "
    "For yes/no questions, respond with only Yes or No.\n\n"
    "Question: {question}\n\n"
    "Answer:"
)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def build_prompt(question: str) -> str:
    """Build the canonical prompt for a yes/no question (with image token)."""
    return PROMPT_TEMPLATE.format(question=question)


def build_prompt_text_only(question: str) -> str:
    """Build a text-only prompt (no <start_of_image> token)."""
    return PROMPT_TEMPLATE_TEXT_ONLY.format(question=question)


def margin_from_logits(logits_last, yes_ids=None, no_ids=None):
    """Compute yes-minus-no margin from last-position logits.

    Args:
        logits_last: 1-D tensor of shape [vocab_size].
        yes_ids: List of token IDs for "yes". Defaults to canonical.
        no_ids: List of token IDs for "no". Defaults to canonical.

    Returns:
        float margin (positive = model favours "yes").
    """
    if yes_ids is None:
        yes_ids = [CANONICAL_YES_ID]
    if no_ids is None:
        no_ids = [CANONICAL_NO_ID]
    yes_logit = max(logits_last[tid].item() for tid in yes_ids)
    no_logit = max(logits_last[tid].item() for tid in no_ids)
    return yes_logit - no_logit


def prediction_from_margin(margin: float) -> str:
    """Return 'yes' if margin > 0, else 'no'."""
    return "yes" if margin > 0 else "no"


# ---------------------------------------------------------------------------
# Reproducibility helpers
# ---------------------------------------------------------------------------

def set_all_seeds(seed: int):
    """Set Python, NumPy, and PyTorch seeds for reproducibility."""
    import random as _random
    _random.seed(seed)
    import numpy as _np
    _np.random.seed(seed)
    try:
        import torch as _torch
        _torch.manual_seed(seed)
        if _torch.cuda.is_available():
            _torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_run_provenance(seed: int, command: str = "") -> dict:
    """Build a provenance snapshot for the current run.

    Includes git commit, Python/package versions, seed, and command.
    """
    import subprocess
    import sys as _sys
    import datetime

    prov: dict = {
        "timestamp": datetime.datetime.now().isoformat(),
        "seed": seed,
        "python_version": _sys.version,
    }

    if command:
        prov["command"] = command

    # Git commit
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, cwd=str(PROJECT_ROOT), timeout=5,
        )
        if result.returncode == 0:
            prov["git_commit"] = result.stdout.strip()

        result2 = subprocess.run(
            ["git", "diff", "--stat", "--no-color"],
            capture_output=True, text=True, cwd=str(PROJECT_ROOT), timeout=5,
        )
        if result2.returncode == 0:
            prov["git_dirty"] = bool(result2.stdout.strip())
    except Exception:
        pass

    # Key package versions
    for pkg in ["numpy", "torch", "transformers", "peft", "scipy", "sklearn"]:
        try:
            mod = __import__(pkg)
            prov[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except ImportError:
            pass

    return prov
