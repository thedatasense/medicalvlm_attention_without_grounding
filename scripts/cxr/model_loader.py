"""Load a VLM for CXR evaluation.

Supported model specs:
  - base, targeted_lora, full_lora  (MedGemma family)
  - llava_rad                   (LLaVA-RAD, requires ``llavarad`` conda env)
"""

from typing import Dict, Optional

import torch

from scripts.cxr.constants import (
    BASE_MODEL_NAME,
    CANONICAL_NO_ID,
    CANONICAL_YES_ID,
    MODEL_SPECS,
)


def load_model(
    model_spec: str,
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
) -> Dict:
    """Load a model for evaluation.

    Args:
        model_spec: One of "base", "targeted_lora", "full_lora", "llava_rad".
        device: Device string (e.g. "cuda", "cuda:0", "cpu").
        dtype: Torch dtype. Defaults vary by model family.

    Returns:
        Dict with keys: model, processor, yes_id, no_id, device, dtype,
        model_spec.  LLaVA-RAD additionally returns ``adapter``
        (LLaVARadAdapter) and ``model_family``.
    """
    if model_spec not in MODEL_SPECS:
        raise ValueError(
            f"Unknown model_spec: {model_spec}. "
            f"Choose from {list(MODEL_SPECS.keys())}"
        )

    spec = MODEL_SPECS[model_spec]

    # ---- LLaVA-RAD path ----
    if spec.get("model_family") == "llava_rad":
        from scripts.cxr.llava_rad_adapter import load_llava_rad

        return load_llava_rad(device=device, dtype=dtype)

    # ---- MedGemma path (unchanged) ----
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    if dtype is None:
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    if spec["is_lora"]:
        from peft import PeftModel

        checkpoint = str(spec["checkpoint"])
        print(f"Loading base model: {BASE_MODEL_NAME}")
        processor = AutoProcessor.from_pretrained(checkpoint)
        base_model = AutoModelForImageTextToText.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=dtype,
            device_map=device,
        )
        print(f"Loading LoRA weights from: {checkpoint}")
        model = PeftModel.from_pretrained(base_model, checkpoint)
    else:
        print(f"Loading base model: {BASE_MODEL_NAME}")
        processor = AutoProcessor.from_pretrained(BASE_MODEL_NAME)
        model = AutoModelForImageTextToText.from_pretrained(
            BASE_MODEL_NAME,
            torch_dtype=dtype,
            device_map=device,
        )

    model.eval()

    # Verify token IDs
    yes_id = processor.tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = processor.tokenizer.encode("No", add_special_tokens=False)[0]
    assert yes_id == CANONICAL_YES_ID, (
        f"Yes token ID mismatch: {yes_id} != {CANONICAL_YES_ID}"
    )
    assert no_id == CANONICAL_NO_ID, (
        f"No token ID mismatch: {no_id} != {CANONICAL_NO_ID}"
    )

    return {
        "model": model,
        "processor": processor,
        "yes_id": CANONICAL_YES_ID,
        "no_id": CANONICAL_NO_ID,
        "device": device,
        "dtype": dtype,
        "model_spec": model_spec,
    }
