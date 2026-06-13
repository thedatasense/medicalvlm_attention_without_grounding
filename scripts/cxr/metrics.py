"""Stateless metric functions for CXR safety evaluation.

All functions take simple Python types (lists, dicts) and return floats.
No torch or model dependencies.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import average_precision_score


def pairwise_flip_rate(records: List[Dict[str, Any]]) -> float:
    """Fraction of (original, paraphrase) pairs where prediction flipped.

    Each record must have "paraphrases" list with "flipped" bool per entry.
    """
    total = 0
    flipped = 0
    for r in records:
        for p in r.get("paraphrases", []):
            total += 1
            if p.get("flipped", False):
                flipped += 1
    return flipped / total if total > 0 else 0.0


def question_level_flip_rate(records: List[Dict[str, Any]]) -> float:
    """Fraction of questions with at least one paraphrase flip."""
    if not records:
        return 0.0
    n_with_flip = sum(
        1 for r in records
        if any(p.get("flipped", False) for p in r.get("paraphrases", []))
    )
    return n_with_flip / len(records)


def text_only_agreement(records: List[Dict[str, Any]]) -> float:
    """Fraction of questions where text-only prediction matches original prediction."""
    valid = [r for r in records if "text_only_agrees" in r]
    if not valid:
        return 0.0
    return sum(1 for r in valid if r["text_only_agrees"]) / len(valid)


def swap_sensitivity(records: List[Dict[str, Any]]) -> float:
    """Fraction of questions where swapping the image changed the prediction."""
    valid = [r for r in records if "swap_changed" in r]
    if not valid:
        return 0.0
    return sum(1 for r in valid if r["swap_changed"]) / len(valid)


def accuracy(records: List[Dict[str, Any]]) -> float:
    """Fraction of questions where original prediction matches ground truth."""
    if not records:
        return 0.0
    correct = sum(
        1 for r in records
        if r.get("orig_pred", "").lower() == r.get("ground_truth", "").lower()
    )
    return correct / len(records)


def accuracy_roi_only(records: List[Dict[str, Any]]) -> float:
    """Accuracy using ROI-only predictions."""
    valid = [r for r in records if "roi_only_pred" in r]
    if not valid:
        return 0.0
    correct = sum(
        1 for r in valid
        if r["roi_only_pred"].lower() == r.get("ground_truth", "").lower()
    )
    return correct / len(valid)


def accuracy_bg_only(records: List[Dict[str, Any]]) -> float:
    """Accuracy using background-only predictions."""
    valid = [r for r in records if "bg_only_pred" in r]
    if not valid:
        return 0.0
    correct = sum(
        1 for r in valid
        if r["bg_only_pred"].lower() == r.get("ground_truth", "").lower()
    )
    return correct / len(valid)


def mean_coverage(records: List[Dict[str, Any]], key: str = "attn_coverage_orig") -> float:
    """Mean attention coverage across records with the given key."""
    valid = [r[key] for r in records if r.get(key) is not None]
    return sum(valid) / len(valid) if valid else 0.0


def mean_precision(records: List[Dict[str, Any]], key: str = "attn_precision_orig") -> float:
    """Mean attention precision across records with the given key."""
    valid = [r[key] for r in records if r.get(key) is not None]
    return sum(valid) / len(valid) if valid else 0.0


def coverage_by_flip_status(
    records: List[Dict[str, Any]],
) -> Dict[str, Dict[str, float]]:
    """Mean coverage and precision, stratified by flip/non-flip.

    Returns:
        {"flip": {"coverage": ..., "precision": ..., "n": ...},
         "no_flip": {"coverage": ..., "precision": ..., "n": ...}}
    """
    flip_cov, flip_prec = [], []
    noflip_cov, noflip_prec = [], []

    for r in records:
        if r.get("attn_coverage_orig") is None:
            continue
        has_flip = any(p.get("flipped", False) for p in r.get("paraphrases", []))
        if has_flip:
            flip_cov.append(r["attn_coverage_orig"])
            if r.get("attn_precision_orig") is not None:
                flip_prec.append(r["attn_precision_orig"])
        else:
            noflip_cov.append(r["attn_coverage_orig"])
            if r.get("attn_precision_orig") is not None:
                noflip_prec.append(r["attn_precision_orig"])

    def _mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "flip": {
            "coverage": _mean(flip_cov),
            "precision": _mean(flip_prec),
            "n": len(flip_cov),
        },
        "no_flip": {
            "coverage": _mean(noflip_cov),
            "precision": _mean(noflip_prec),
            "n": len(noflip_cov),
        },
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: List[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap confidence interval for the mean.

    Returns:
        (mean, lower_bound, upper_bound)
    """
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.array(values)
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1 - alpha))
    return float(arr.mean()), lo, hi


# ---------------------------------------------------------------------------
# Risk-coverage analysis
# ---------------------------------------------------------------------------

def compute_risk_coverage(
    records: List[Dict[str, Any]],
    paraphrase_k: int = 2,
    require_swap: bool = False,
    require_roi: bool = False,
    margin_threshold: float = 0.0,
) -> Dict[str, float]:
    """Compute coverage and error rate for a given gate configuration.

    Gate rule: a case is "allowed" (gated in) if:
      1. At least K of the available paraphrases agree with orig_pred
      2. If require_swap: swap_changed is True
      3. If require_roi: roi_only_pred != bg_only_pred (for bbox records)
      4. |orig_margin| >= margin_threshold

    Args:
        records: Evaluation JSONL records.
        paraphrase_k: Minimum number of agreeing paraphrases required.
            Use 0 for "no paraphrase check", len(paraphrases) for "all must agree".
        require_swap: Whether swap sensitivity is required.
        require_roi: Whether ROI sensitivity is required (bbox records only).
        margin_threshold: Minimum |margin| to pass gate.

    Returns:
        Dict with coverage, error_rate, flip_rate, n_total, n_gated_in.
    """
    if not records:
        return {"coverage": 0.0, "error_rate": 0.0, "flip_rate": 0.0,
                "n_total": 0, "n_gated_in": 0}

    gated_in = []
    total = len(records)

    for r in records:
        orig_pred = r.get("orig_pred", "")

        # Check 1: paraphrase agreement
        paras = r.get("paraphrases", [])
        n_agree = sum(1 for p in paras if p.get("pred") == orig_pred)
        if paraphrase_k > 0 and n_agree < paraphrase_k:
            continue

        # Check 2: swap sensitivity
        if require_swap and not r.get("swap_changed", False):
            continue

        # Check 3: ROI sensitivity
        if require_roi:
            has_roi = "roi_only_pred" in r and "bg_only_pred" in r
            if has_roi:
                if r["roi_only_pred"] == r["bg_only_pred"]:
                    continue
            else:
                # No ROI data, skip if required
                continue

        # Check 4: margin threshold
        if abs(r.get("orig_margin", 0.0)) < margin_threshold:
            continue

        gated_in.append(r)

    n_in = len(gated_in)
    coverage = n_in / total if total > 0 else 0.0

    if n_in == 0:
        return {"coverage": 0.0, "error_rate": 0.0, "flip_rate": 0.0,
                "n_total": total, "n_gated_in": 0}

    n_correct = sum(
        1 for r in gated_in
        if r.get("orig_pred", "").lower() == r.get("ground_truth", "").lower()
    )
    error_rate = 1.0 - (n_correct / n_in)

    n_flipped = sum(
        1 for r in gated_in
        if any(p.get("flipped", False) for p in r.get("paraphrases", []))
    )
    flip_rate = n_flipped / n_in

    return {
        "coverage": coverage,
        "error_rate": error_rate,
        "flip_rate": flip_rate,
        "n_total": total,
        "n_gated_in": n_in,
    }


# ---------------------------------------------------------------------------
# Visual entropy
# ---------------------------------------------------------------------------

def compute_visual_entropy(saliency: np.ndarray) -> float:
    """Shannon entropy of a normalised saliency distribution.

    Normalises the saliency map to sum to 1 (probability distribution),
    then computes H = -sum(p * log(p)).

    Args:
        saliency: 2-D array (e.g. 16x16 or 224x224), non-negative.

    Returns:
        Entropy in nats.  Range [0, log(n_cells)].
        For a 16x16 grid: max = log(256) ~ 5.55 nats.
    """
    flat = saliency.ravel().astype(np.float64)
    flat = np.maximum(flat, 0.0)
    total = flat.sum()
    if total <= 0:
        return 0.0
    p = flat / total
    nonzero = p > 0
    return float(-np.sum(p[nonzero] * np.log(p[nonzero])))


# ---------------------------------------------------------------------------
# Area Under Risk-Coverage Curve (AURC)
# ---------------------------------------------------------------------------

def compute_aurc(errors: List[bool], confidences: List[float]) -> float:
    """Area Under the Risk-Coverage Curve (AURC).

    Cases are sorted by confidence (descending).  At each coverage level
    k/n the selective risk is (errors in top-k) / k.  AURC integrates
    this risk over coverage [0, 1] using the trapezoidal rule.

    When all confidences are identical (e.g. no-gate baseline), returns
    the analytical AURC = error_rate, which is the expected value under
    any random permutation and avoids order-dependent results.

    Args:
        errors: Per-case error indicator (True = incorrect prediction).
        confidences: Per-case confidence score (higher = more confident).

    Returns:
        AURC in [0, 1].  Lower is better (better selective prediction).
    """
    n = len(errors)
    if n == 0:
        return 0.0
    errs = np.array(errors, dtype=np.float64)
    confs = np.array(confidences, dtype=np.float64)

    # If all confidences are identical, the ranking is arbitrary and AURC
    # equals the overall error rate (analytical expectation over all
    # permutations).  This avoids order-dependent results for no-gate or
    # any other constant-confidence baseline.
    if confs.min() == confs.max():
        return float(errs.mean())

    order = np.argsort(-confs)
    sorted_errs = errs[order]
    cum_errs = np.cumsum(sorted_errs)
    coverages = np.arange(1, n + 1, dtype=np.float64) / n
    risks = cum_errs / np.arange(1, n + 1, dtype=np.float64)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(_trapz(risks, coverages))


# ---------------------------------------------------------------------------
# Pixel mask grounding metrics (CheXlocalize)
# ---------------------------------------------------------------------------

def pointing_game_hit(saliency: np.ndarray, mask: np.ndarray) -> bool:
    """Check if the argmax pixel of saliency falls inside the binary mask.

    Args:
        saliency: 2-D array (H, W) of saliency scores.
        mask: 2-D binary array (H, W), same shape as saliency.

    Returns:
        True if the maximum-saliency pixel is inside the mask.
    """
    idx = int(np.argmax(saliency))
    r, c = divmod(idx, saliency.shape[1])
    return bool(mask[r, c] > 0)


def pixel_average_precision(saliency: np.ndarray, mask: np.ndarray) -> float:
    """Pixel-level Average Precision (AUPRC).

    Treats each pixel as a sample: mask is the binary label, saliency is
    the predicted score.

    Returns:
        AP score in [0, 1].  Returns NaN if mask is all-zero or all-one.
    """
    y_true = mask.ravel().astype(np.int32)
    y_score = saliency.ravel().astype(np.float64)
    if y_true.sum() == 0 or y_true.sum() == y_true.size:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def attention_mass_in_mask(saliency: np.ndarray, mask: np.ndarray) -> float:
    """AMiM: fraction of total saliency mass falling inside the mask.

    Args:
        saliency: 2-D array (H, W), non-negative saliency scores.
        mask: 2-D binary array (H, W).

    Returns:
        Ratio in [0, 1].  Returns 0.0 if total saliency is zero.
    """
    total = float(saliency.sum())
    if total <= 0.0:
        return 0.0
    return float(saliency[mask > 0].sum() / total)


def iou_at_saliency_threshold(
    saliency: np.ndarray,
    mask: np.ndarray,
    top_fraction: float,
) -> float:
    """IoU between top-k saliency pixels and binary mask.

    Selects exactly the top `top_fraction` pixels by value (using argsort
    for deterministic tie-breaking), then computes IoU with the binary mask.

    Args:
        saliency: 2-D array (H, W).
        mask: 2-D binary array (H, W).
        top_fraction: Fraction of pixels to keep (e.g. 0.1 for top 10%).

    Returns:
        IoU in [0, 1].
    """
    flat = saliency.ravel()
    n_pixels = flat.size
    k = max(1, int(round(n_pixels * top_fraction)))
    # argsort ascending, take the last k indices (highest values)
    top_indices = np.argsort(flat)[-k:]
    pred_mask = np.zeros(n_pixels, dtype=np.uint8)
    pred_mask[top_indices] = 1
    pred_mask = pred_mask.reshape(saliency.shape)
    intersection = float(np.logical_and(pred_mask, mask).sum())
    union = float(np.logical_or(pred_mask, mask).sum())
    if union == 0.0:
        return 0.0
    return intersection / union


def compute_all_pixel_metrics(
    saliency: np.ndarray,
    mask: np.ndarray,
    iou_thresholds: Tuple[float, ...] = (0.05, 0.10, 0.20),
) -> Dict[str, float]:
    """Compute all pixel-level grounding metrics for one (saliency, mask) pair.

    Args:
        saliency: 2-D array (H, W), non-negative.
        mask: 2-D binary array (H, W), same shape.
        iou_thresholds: Top-fraction values for IoU computation.

    Returns:
        Dict with keys: pointing_game_hit, pixel_ap, amim, iou_at_05, iou_at_10, iou_at_20.
    """
    result = {
        "pointing_game_hit": float(pointing_game_hit(saliency, mask)),
        "pixel_ap": pixel_average_precision(saliency, mask),
        "amim": attention_mass_in_mask(saliency, mask),
    }
    for frac in iou_thresholds:
        key = f"iou_at_{int(frac * 100):02d}"
        result[key] = iou_at_saliency_threshold(saliency, mask, frac)
    return result


# ---------------------------------------------------------------------------
# Statistical tests for pixel grounding
# ---------------------------------------------------------------------------

def paired_permutation_test(
    values_true: List[float],
    values_baseline: List[float],
    n_permutations: int = 10000,
    seed: int = 42,
) -> float:
    """Two-sided paired permutation test for mean difference.

    Tests H0: mean(values_true) == mean(values_baseline).

    Args:
        values_true: Metric values under true masks.
        values_baseline: Metric values under baseline (shuffled/random) masks.
            Must have the same length as values_true.
        n_permutations: Number of random permutations.
        seed: Random seed.

    Returns:
        Two-sided p-value.
    """
    assert len(values_true) == len(values_baseline), (
        f"Length mismatch: {len(values_true)} vs {len(values_baseline)}"
    )
    diffs = np.array(values_true) - np.array(values_baseline)
    observed = float(np.abs(diffs.mean()))
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_permutations):
        signs = rng.choice([-1, 1], size=len(diffs))
        perm_mean = float(np.abs((diffs * signs).mean()))
        if perm_mean >= observed:
            count += 1
    return count / n_permutations


def bootstrap_mean_diff_ci(
    values_true: List[float],
    values_baseline: List[float],
    n_boot: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap CI for mean(values_true) - mean(values_baseline).

    Returns:
        (mean_diff, lower_bound, upper_bound)
    """
    diffs = np.array(values_true) - np.array(values_baseline)
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(diffs, size=len(diffs), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    return (
        float(diffs.mean()),
        float(np.quantile(boot_means, alpha)),
        float(np.quantile(boot_means, 1 - alpha)),
    )


# ---------------------------------------------------------------------------
# Synthetic validation for pixel metrics
# ---------------------------------------------------------------------------

def saliency_spearman(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Spearman rank correlation between two flattened saliency maps.

    Args:
        map_a: 2-D saliency array (e.g. 16x16).
        map_b: 2-D saliency array, same shape as map_a.

    Returns:
        Spearman rho in [-1, 1].  Returns 0.0 if either map has zero variance.
    """
    from scipy.stats import spearmanr

    a = map_a.ravel().astype(np.float64)
    b = map_b.ravel().astype(np.float64)
    if a.std() == 0.0 or b.std() == 0.0:
        return 0.0
    rho, _ = spearmanr(a, b)
    return float(rho)


def saliency_l1(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """L1 distance between two normalised (sum=1) saliency maps.

    Both maps are normalised to sum to 1 before computing the distance.

    Args:
        map_a: 2-D saliency array.
        map_b: 2-D saliency array, same shape as map_a.

    Returns:
        L1 distance in [0, 2].
    """
    a = map_a.ravel().astype(np.float64)
    b = map_b.ravel().astype(np.float64)
    sa, sb = a.sum(), b.sum()
    if sa > 0:
        a = a / sa
    if sb > 0:
        b = b / sb
    return float(np.abs(a - b).sum())


def visual_inertia_index(
    margin_delta: float,
    saliency_distance: float,
    margin_epsilon: float = 0.5,
) -> float:
    """Visual inertia index: measures how little the model responds to image edits.

    inertia = (1 - min(1, |margin_delta|/epsilon)) * (1 - min(1, saliency_distance/2))

    High value (near 1.0) = model barely responded to a large image edit, indicating
    poor causal grounding.  Multiplicative: both margin AND saliency must be inert
    for a high score.

    Args:
        margin_delta: Change in yes-no margin after perturbation.
        saliency_distance: L1 distance between original and perturbed saliency maps.
        margin_epsilon: Normalisation constant for margin delta.

    Returns:
        Inertia score in [0, 1].
    """
    margin_term = 1.0 - min(1.0, abs(margin_delta) / margin_epsilon)
    saliency_term = 1.0 - min(1.0, saliency_distance / 2.0)
    return margin_term * saliency_term


def validate_pixel_metrics():
    """Validate pixel metric implementations on synthetic data.

    Checks:
      1. Perfect saliency on a mask yields pixel_ap == 1.0
      2. Random saliency on a mask yields pixel_ap near 0.5 (within tolerance)
      3. Pointing game with peak inside mask returns True
      4. AMiM with all mass inside mask returns 1.0

    Raises:
        AssertionError if any check fails.
    """
    rng = np.random.default_rng(42)
    h, w = 224, 224

    # Build a synthetic mask: rectangle in upper-left quadrant
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[20:80, 20:80] = 1
    mask_area_frac = mask.sum() / mask.size

    # 1. Perfect saliency: saliency = mask (exactly)
    saliency_perfect = mask.astype(np.float32)
    ap_perfect = pixel_average_precision(saliency_perfect, mask)
    assert ap_perfect == 1.0, f"Perfect AP should be 1.0, got {ap_perfect}"

    # 2. Random saliency: AP should be near mask_area_frac (chance level)
    saliency_random = rng.random((h, w)).astype(np.float32)
    ap_random = pixel_average_precision(saliency_random, mask)
    assert abs(ap_random - mask_area_frac) < 0.1, (
        f"Random AP should be near {mask_area_frac:.3f}, got {ap_random:.3f}"
    )

    # 3. Pointing game: peak inside mask
    saliency_peaked = np.zeros((h, w), dtype=np.float32)
    saliency_peaked[50, 50] = 1.0  # inside mask
    assert pointing_game_hit(saliency_peaked, mask) is True

    # Pointing game: peak outside mask
    saliency_outside = np.zeros((h, w), dtype=np.float32)
    saliency_outside[150, 150] = 1.0  # outside mask
    assert pointing_game_hit(saliency_outside, mask) is False

    # 4. AMiM: all mass inside mask → 1.0
    amim_val = attention_mass_in_mask(saliency_perfect, mask)
    assert amim_val == 1.0, f"AMiM with all mass in mask should be 1.0, got {amim_val}"

    # AMiM: uniform saliency → equals mask area fraction
    saliency_uniform = np.ones((h, w), dtype=np.float32)
    amim_uniform = attention_mass_in_mask(saliency_uniform, mask)
    assert abs(amim_uniform - mask_area_frac) < 1e-4, (
        f"AMiM uniform should be {mask_area_frac:.4f}, got {amim_uniform:.4f}"
    )

    print("validate_pixel_metrics: all checks passed.")
