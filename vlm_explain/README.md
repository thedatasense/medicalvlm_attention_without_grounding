# VLM Explainer Module

Core explainability framework for Vision-Language Models in medical imaging, with attribution methods and grounding verification via occlusion testing.

## Module Structure

```
vlm_explain/
├── __init__.py                  # Module exports
├── explainer.py                 # Base VLM explainer class
├── medgemma_explainer.py        # MedGemma with DEX-AR, Grad-ECLIP, occlusion
├── llavarad_explainer.py        # LLaVA-RAD specific explainer
├── gradio_app.py                # Interactive Gradio demo application
└── README.md                    # This file
```

## Components

### `explainer.py` - Base VLM Explainer

Abstract base class for VLM explanation methods:

**Core Methods:**
- `prepare_inputs()` - Input preprocessing
- `generate()` - Answer generation
- `find_image_span()` - Image token localization
- `raw_attn_map()` - Cross-modal attention extraction
- `grad_map()` - Gradient-based attribution (IG, Grad×Input)
- `tam_map()` - TAM deconfounded attention
- `cleann_set()` - CLEANN explaining sets

**Faithfulness Metrics:**
- `auc_batched()` - Fast batched deletion/insertion AUC
- `deletion_insertion_auc()` - Standard AUC computation

### `medgemma_explainer.py` - MedGemma Explainer

Extended explainer for MedGemma with advanced attribution and grounding verification:

**New Attribution Methods:**
- `dex_ar_attribution()` - **DEX-AR**: Dynamic Explicit Attention Reweighting
- `grad_eclip_attribution()` - **Grad-ECLIP**: Gradient at multi-modal projector

**Occlusion Testing (Grounding Verification):**
- `compute_margin_score()` - Margin-based scoring: `logit(target) - logit(alt)`
- `soft_half_masks()` - Soft left/right masks with Gaussian blur edges
- `apply_soft_occlusion()` - Alpha blending with blurred fill
- `occlusion_test_halves()` - Main half-plane occlusion test
- `occlusion_test_masks()` - Lung mask based occlusion
- `occlusion_control_corners()` - Laterality marker control test
- `occlusion_control_background()` - Background corruption sensitivity

### `llavarad_explainer.py` - LLaVA-RAD Explainer

Extends base explainer for LLaVA-RAD with:
- LLaVA conversation templates
- CLIP ViT-L/14 vision encoder support
- Thread-safe inference with locks
- Adaptive system prompts

### `gradio_app.py` - Interactive Demo

Web-based demo application with:
- Image upload and question input
- Multiple attribution method visualization (DEX-AR, Grad-ECLIP, Raw Attention)
- Occlusion-based grounding tests
- Side-by-side comparison of methods

## Usage

### Quick Start with Gradio App

```bash
# Setup environment
./setup_explainer_env.sh

# Launch demo app
python vlm_explain/gradio_app.py
# Open http://localhost:7860
```

### MedGemma Example (New API)

```python
from vlm_explain import MedGemmaExplainer
from PIL import Image

# Create explainer (auto-loads model)
explainer = MedGemmaExplainer("google/medgemma-4b-it")

# Load image
image = Image.open("chest_xray.jpg")
prompt = "Is there a finding in the right lung?"

# Generate attribution maps
dex_ar = explainer.dex_ar_attribution(image, prompt, target_text="Yes")
grad_eclip = explainer.grad_eclip_attribution(image, prompt, target_text="Yes")

# Visualize
explainer.show_maps([dex_ar['heatmap'], grad_eclip['heatmap']],
                    image, titles=['DEX-AR', 'Grad-ECLIP'])

# Test grounding via occlusion
result = explainer.occlusion_test_halves(
    image, prompt, target="Right", alt="Left"
)
print(f"Grounded: {result['grounded']}")
print(f"Drop ratio: {result['drop_right']/max(result['drop_left'], 0.001):.1f}x")
```

### LLaVA-RAD Example

```python
from vlm_explain import LLaVARadExplainer
from llava.model.builder import load_pretrained_model

# Load LLaVA-RAD
tokenizer, model, image_processor, _ = load_pretrained_model(
    "microsoft/llava-rad",
    "lmsys/vicuna-7b-v1.5",
    "llavarad"
)

# Create explainer
explainer = LLaVARadExplainer(model, tokenizer, image_processor)

# Prepare inputs
inputs = explainer.prepare_inputs(
    image="chest_xray.jpg",
    prompt="Is there pneumonia?"
)

# Generate with adaptive prompting
output = explainer.generate(inputs, max_new_tokens=50)

# Get explanations
attn_map = explainer.raw_attn_map(inputs, target_t=5)
grad_map = explainer.grad_map(inputs, target_t=5, mode="integrated")
```

## Attribution Methods

### 1. DEX-AR (Dynamic Explicit Attention Reweighting)

Gradient of target logit w.r.t. attention maps with dynamic head filtering:

```python
from vlm_explain import MedGemmaExplainer

explainer = MedGemmaExplainer("google/medgemma-4b-it")

# Generate attribution
result = explainer.dex_ar_attribution(
    image_pil,
    prompt="Is there a finding in the right lung?",
    target_text="Yes"
)

heatmap = result['heatmap']       # (H, W) numpy array
head_weights = result['head_weights']  # Per-head importance
```

**Algorithm:**
1. Forward pass with `output_attentions=True`
2. Compute gradient of `logit(target)` w.r.t. attention tensors
3. For each head: `w = ReLU(max(grad_vis) - max(grad_text))`
4. Weight attention by head importance: `cam = sum(w_h * attn_h)`

### 2. Grad-ECLIP (Gradient at Multi-Modal Projector)

Channel + spatial importance at the vision-language boundary:

```python
result = explainer.grad_eclip_attribution(
    image_pil,
    prompt="Is there a finding in the right lung?",
    target_text="Yes"
)

heatmap = result['heatmap']
channel_importance = result['channel_importance']
```

**Algorithm:**
1. Hook activations at multi-modal projector output
2. Compute gradient of `logit(target)` w.r.t. activations
3. Channel importance: `c = mean(|grad|, dim=spatial)`
4. Spatial importance: `s = sum(c * |activation|, dim=channel)`

### 3. Raw Attention

Direct visualization of attention weights to image tokens:

```python
result = explainer.raw_attn_map(
    inputs,
    target_t=5,
    layers=[-1],           # Last layer
    agg_head="entropy",    # Entropy-weighted heads
    agg_layer="mean"       # Mean across layers
)
heatmap = result['heatmap']
```

### 4. Integrated Gradients (Legacy)
```python
grad_map = explainer.grad_map(
    inputs,
    target_t=5,
    mode="integrated",     # or "grad_x_input", "grad_only"
    steps=32              # Integration steps
)
```

### 5. TAM (Deconfounded Attention)
```python
# Get context tokens
context_indices = explainer.select_context_by_llr(inputs, target_t=5, n_context=15)

# Get context CAMs
context_cams = [
    explainer.raw_attn_map(inputs, target_t=ctx_t)['heatmap']
    for ctx_t in context_indices
]

# Compute TAM
tam_map = explainer.tam_map(
    raw_cam=attn_map,
    context_cams=context_cams,
    alpha=0.01  # Ridge regression parameter
)
```

---

## Occlusion Testing (Grounding Verification)

Verify that model answers are grounded in visual evidence rather than language priors.

### Half-Plane Occlusion Test

For laterality questions (left vs right lung), test if occluding the target side affects the answer:

```python
result = explainer.occlusion_test_halves(
    image_pil,
    prompt="Is there a finding in the right lung?",
    target="Right",
    alt="Left",
    blur_radius=15
)

print(f"Original margin: {result['score_original']:.3f}")
print(f"Drop when left occluded: {result['drop_left']:.3f}")
print(f"Drop when right occluded: {result['drop_right']:.3f}")
print(f"Grounded: {result['grounded']}")  # True if drop_right > drop_left
```

**Margin Score:** `score = logit(target) - logit(alt)`

This cancels generic bias (e.g., model always preferring "Yes") and measures relative confidence.

**Grounding Criterion:** For target "Right", the model is grounded if:
- Occluding the RIGHT side causes a larger drop than occluding the LEFT side
- i.e., `drop_right > drop_left`

### Control Tests

**Corner Marker Occlusion:**
```python
result = explainer.occlusion_control_corners(
    image_pil, prompt, target="Right", alt="Left",
    corner_fraction=0.1
)
# Check if model relies on L/R markers in corners
```

**Background Corruption:**
```python
result = explainer.occlusion_control_background(
    image_pil, prompt, target="Right", alt="Left",
    mask_area_fraction=0.25
)
# Test sensitivity to non-lung regions
```

## 📊 Faithfulness Metrics

### Batched AUC (Fast)
```python
auc_result = explainer.auc_batched(
    pv=inputs['pixel_values'],
    pv_blur=blurred_baseline,
    ranks=importance_ranks,
    gH=grid_height, gW=grid_width,
    input_ids=inputs['input_ids'],
    attention_mask=inputs['attention_mask'],
    yes_id=yes_token_id, no_id=no_token_id,
    steps=50,
    sigma=1.7,           # Gaussian smoothing
    alpha_scale=0.7,     # Mask strength
    chunk=8,             # Batch chunk size
    compute_ins=True     # Compute insertion
)

print(f"Deletion AUC: {auc_result['auc_del']:.3f}")
print(f"Insertion AUC: {auc_result['auc_ins']:.3f}")
print(f"Drop@50: {auc_result['drop50']:.3f}")
```

## Key Features

- **Multi-Model Support**: MedGemma-4B, MedGemma-27B, LLaVA-RAD
- **Advanced Attribution**: DEX-AR, Grad-ECLIP, Raw Attention, Integrated Gradients
- **Grounding Verification**: Margin-based occlusion testing with soft masks
- **Robust Faithfulness**: Deletion/Insertion AUC with proper baselines
- **Interactive Demo**: Gradio app for visual exploration
- **Efficient Computation**: Batched GPU processing, torch.compile support

## 📝 Implementation Notes

### Image Token Localization

**MedGemma (SigLIP):**
- Patch size: 14×14
- Pooling: 4×4 average pooling
- Grid: (H/14/4) × (W/14/4)
- For 224×224: 4×4 = 16 tokens

**LLaVA-RAD (CLIP ViT-L/14):**
- Patch size: 14×14
- No pooling
- Grid: (H/14) × (W/14)
- For 224×224: 16×16 = 256 tokens

### Score Orientation

Automatic orientation ensures deletion curves descend from 1→0:
```python
sgn = sign(y_orig - y_full)
normalized = (sgn * y - sgn * y_full) / (sgn * y_orig - sgn * y_full)
```

### Mask Smoothing

Gaussian blur for smooth transitions:
```python
mask = F.avg_pool2d(mask, kernel_size=5, stride=1, padding=2)
mask = (mask * alpha_scale).clamp(0, 1)
```

## See Also

- **Tests**: `tests/test_attribution_visual.py`, `tests/test_occlusion.py`
- **Documentation**: `docs/model_architectures.md`
- **Demo Script**: `run_explainer_demo.py`
- **Root README**: Project overview and workflow
