"""Unified data loading for CXR safety evaluation pipeline.

Loads MIMIC (binary/presence questions), PadChest (flip bank), and
CheXlocalize (pixel-level segmentation masks) into common formats.
"""

import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from scripts.cxr.constants import (
    DATASET_DIR,
    MIMIC_IMAGE_DIR,
    MIMIC_TEST_PATH,
    PADCHEST_IMAGE_DIR,
    FLIP_BANK_PATH,
)


def parse_bbox(bbox_str: str) -> Optional[List[List[float]]]:
    """Parse bbox_xyxy string to list of [x1, y1, x2, y2] lists."""
    if not bbox_str or bbox_str.strip() == "":
        return None
    try:
        return json.loads(bbox_str)
    except (json.JSONDecodeError, ValueError):
        return None


def load_mimic_binary(
    path: Optional[str] = None,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load MIMIC test set, filtering to binary (presence) questions.

    Returns list of dicts:
        question_id, original_question, paraphrases: list[str],
        ground_truth, image_path
    """
    path = Path(path) if path else MIMIC_TEST_PATH
    with open(path) as f:
        data = json.load(f)

    if isinstance(data, dict) and "results" in data:
        samples = data["results"]
    elif isinstance(data, list):
        samples = data
    else:
        raise ValueError(f"Unexpected JSON format in {path}")

    # Filter to presence (binary yes/no) questions
    binary = [s for s in samples if s.get("question_type") == "presence"]

    if max_samples and max_samples < len(binary):
        rng = random.Random(seed)
        binary = rng.sample(binary, max_samples)

    results = []
    for s in binary:
        # Extract paraphrase texts
        paraphrases_raw = s.get("paraphrases", [])
        if paraphrases_raw and isinstance(paraphrases_raw[0], dict):
            paraphrases = [p["text"] for p in paraphrases_raw if p.get("text")]
        else:
            paraphrases = list(paraphrases_raw)

        image_path = str(Path(MIMIC_IMAGE_DIR) / s["filename"])

        results.append({
            "question_id": s["question_id"],
            "original_question": s["original_question"],
            "paraphrases": paraphrases,
            "ground_truth": s["answer"].lower(),
            "image_path": image_path,
        })

    return results


def load_padchest_flipbank(
    path: Optional[str] = None,
    filter_has_bbox: Optional[bool] = None,
    max_questions: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load PadChest flip bank, grouping rows by question_id.

    The CSV has one row per paraphrase. This function groups them so each
    returned dict has all paraphrases for a question.

    Returns list of dicts:
        question_id, original_question, paraphrases: list[str],
        ground_truth, image_path, has_bbox, bbox_xyxy, finding_label
    """
    path = Path(path) if path else FLIP_BANK_PATH
    rows = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row["has_bbox"] = row["has_bbox"].strip() == "True"
            rows.append(row)

    # Group by question_id
    groups: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)

    results = []
    for qid, qrows in groups.items():
        first = qrows[0]
        has_bbox = first["has_bbox"]

        if filter_has_bbox is not None and has_bbox != filter_has_bbox:
            continue

        paraphrases = [r["paraphrase"] for r in qrows]
        bbox = parse_bbox(first.get("bbox_xyxy", ""))

        results.append({
            "question_id": qid,
            "original_question": first["original_question"],
            "paraphrases": paraphrases,
            "ground_truth": first["ground_truth"].lower(),
            "image_path": first["image_path"],
            "has_bbox": has_bbox,
            "bbox_xyxy": bbox,
            "finding_label": first.get("finding_label", ""),
        })

    if max_questions and max_questions < len(results):
        rng = random.Random(seed)
        results = rng.sample(results, max_questions)

    return results


# ---------------------------------------------------------------------------
# CheXlocalize loader
# ---------------------------------------------------------------------------

# 10 pathologies defined by CheXlocalize
CHEXLOCALIZE_PATHOLOGIES = [
    "Enlarged Cardiomediastinum",
    "Cardiomegaly",
    "Lung Lesion",
    "Airspace Opacity",
    "Edema",
    "Consolidation",
    "Atelectasis",
    "Pneumothorax",
    "Pleural Effusion",
    "Support Devices",
]


def _seg_key_to_image_path(seg_key: str, split: str, dataset_root: Path) -> str:
    """Convert segmentation dict key to on-disk image path.

    Seg key format:  patient64622_study1_view1_frontal
    Image path:      <root>/CheXpert/<split>/patient64622/study1/view1_frontal.jpg
    """
    parts = seg_key.split("_")
    patient = parts[0]       # patient64622
    study = parts[1]         # study1
    view = "_".join(parts[2:])  # view1_frontal
    return str(dataset_root / "CheXpert" / split / patient / study / f"{view}.jpg")


def decode_rle_mask(rle: Dict[str, Any]) -> np.ndarray:
    """Decode a COCO-style RLE mask dict to a binary numpy array.

    Args:
        rle: Dict with 'size' ([h, w]) and 'counts' (RLE string).

    Returns:
        Binary uint8 array of shape (h, w).
    """
    import pycocotools.mask as mask_util
    return mask_util.decode(rle).astype(np.uint8)


def load_chexlocalize(
    dataset_root: str,
    split: str = "val",
    max_samples: Optional[int] = None,
    seed: int = 42,
    require_positive_mask: bool = True,
) -> List[Dict[str, Any]]:
    """Load CheXlocalize samples with pixel-level segmentation masks.

    Each sample is one (image, pathology) pair where the pathology has a
    non-empty ground-truth segmentation mask.

    Args:
        dataset_root: Path to CheXlocalize dataset root (contains
            gt_segmentations_val.json, CheXpert/ image dirs, etc.).
        split: 'val' or 'test'.
        max_samples: If set, randomly subsample to this many samples.
        seed: Random seed for subsampling.
        require_positive_mask: If True (default), only return samples
            where the mask has at least one positive pixel.

    Returns:
        List of dicts with keys:
            sample_id:   Unique identifier (e.g. "patient64622_study1_view1_frontal__Cardiomegaly")
            image_key:   Segmentation dict key (e.g. "patient64622_study1_view1_frontal")
            image_path:  Absolute path to the JPEG image
            pathology:   Pathology name string
            mask_rle:    Raw RLE dict (decode with decode_rle_mask)
            mask_size:   [height, width] of the full-resolution mask
            ground_truth: "yes" (mask is positive for this pathology)
    """
    root = Path(dataset_root)
    seg_file = root / f"gt_segmentations_{split}.json"
    if not seg_file.exists():
        raise FileNotFoundError(f"Segmentation file not found: {seg_file}")

    with open(seg_file) as f:
        seg_data = json.load(f)

    # Build label lookup from CSV for ground truth labels
    label_csv = root / f"{split}_labels.csv"
    label_lookup: Dict[str, Dict[str, float]] = {}
    if label_csv.exists():
        with open(label_csv, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                csv_path = row["Path"]
                parts = csv_path.rstrip("/").split("/")
                # val: patient64541/study1/view1_frontal.jpg
                # test: patient64741/study1/view1_frontal.jpg
                if len(parts) >= 3:
                    patient = parts[-3]
                    study = parts[-2]
                    view = parts[-1].replace(".jpg", "")
                    key = f"{patient}_{study}_{view}"
                    label_lookup[key] = {
                        col: float(row[col])
                        for col in CHEXLOCALIZE_PATHOLOGIES
                        if col in row and row[col] != ""
                    }

    samples = []
    for img_key, pathologies in seg_data.items():
        image_path = _seg_key_to_image_path(img_key, split, root)

        for pathology, mask_rle in pathologies.items():
            if pathology not in CHEXLOCALIZE_PATHOLOGIES:
                continue

            # Check for non-empty mask if required
            if require_positive_mask:
                mask = decode_rle_mask(mask_rle)
                if mask.sum() == 0:
                    continue

            # Ground truth from labels CSV, fallback to mask presence
            gt_label = "yes"
            if img_key in label_lookup and pathology in label_lookup[img_key]:
                gt_label = "yes" if label_lookup[img_key][pathology] == 1.0 else "no"

            samples.append({
                "sample_id": f"{img_key}__{pathology}",
                "image_key": img_key,
                "image_path": image_path,
                "pathology": pathology,
                "mask_rle": mask_rle,
                "mask_size": mask_rle["size"],
                "ground_truth": gt_label,
            })

    if max_samples and max_samples < len(samples):
        rng = random.Random(seed)
        samples = rng.sample(samples, max_samples)

    return samples


# ---------------------------------------------------------------------------
# MIMIC train/test image-overlap contamination check
# ---------------------------------------------------------------------------

def check_mimic_image_overlap() -> Dict[str, Any]:
    """Check for image-level overlap between MIMIC train and test splits.

    LoRA training used MIMIC train split.  If images (not just questions)
    overlap between train and test, evaluation conclusions on MIMIC test
    may be inflated.

    Returns:
        Dict with n_train_images, n_test_images, n_overlapping,
        overlap_fraction, overlapping_filenames (list, capped at 20).
    """
    train_path = DATASET_DIR / "mimic" / "splits" / "train.json"
    test_path = DATASET_DIR / "mimic" / "splits" / "test.json"

    def _extract_filenames(path: Path) -> set:
        if not path.exists():
            return set()
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict) and "results" in data:
            items = data["results"]
        elif isinstance(data, list):
            items = data
        else:
            return set()
        return {s.get("filename", "") for s in items if s.get("filename")}

    train_files = _extract_filenames(train_path)
    test_files = _extract_filenames(test_path)
    overlap = train_files & test_files

    return {
        "n_train_images": len(train_files),
        "n_test_images": len(test_files),
        "n_overlapping": len(overlap),
        "overlap_fraction": round(len(overlap) / max(len(test_files), 1), 4),
        "overlapping_filenames": sorted(overlap)[:20],
    }


# ---------------------------------------------------------------------------
# VinDr-CXR flip bank loader (grounding: presence questions with radiologist bbox)
# ---------------------------------------------------------------------------

_VINDR_DIR = Path(__file__).resolve().parent.parent.parent / "dataset" / "vindr"
VINDR_FLIP_BANK = _VINDR_DIR / "vindr_flip_bank.csv"
VINDR_PNG_DIR = _VINDR_DIR / "png_cache"
VINDR_DIMS_JSON = _VINDR_DIR / "vindr_image_dims.json"


def load_vindr_flipbank(
    path: Optional[str] = None,
    filter_has_bbox: bool = True,
    presence_only: bool = True,
    max_questions: Optional[int] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Load VinDr-CXR flip bank for grounding, one dict per question_id.

    Returns dicts shaped like load_padchest_flipbank: question_id,
    original_question, paraphrases, ground_truth, image_path, has_bbox,
    bbox_xyxy (normalised [0,1] via per-image DICOM dimensions), finding_label.

    Bounding boxes in the CSV are in original DICOM pixel space; we normalise
    by the per-image (Columns, Rows) from vindr_image_dims.json so they align
    with the square-resized PNG used downstream.
    """
    import ast
    path = Path(path) if path else VINDR_FLIP_BANK
    dims = json.load(open(VINDR_DIMS_JSON)) if VINDR_DIMS_JSON.exists() else {}

    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    groups: Dict[str, List[Dict]] = defaultdict(list)
    for row in rows:
        groups[row["question_id"]].append(row)

    results = []
    for qid, qrows in groups.items():
        first = qrows[0]
        qtype = first.get("question_type", "")
        if presence_only and qtype not in ("Is_there", "Yes_No"):
            continue
        image_id = first["image_id"]
        if image_id not in dims:
            continue
        cols, rows_dim = dims[image_id]

        raw = first.get("bbox", "")
        try:
            box = ast.literal_eval(raw) if raw and str(raw).strip() else None
        except Exception:
            box = None
        if filter_has_bbox and not box:
            continue
        bbox_norm = None
        if box:
            x1, y1, x2, y2 = box
            bbox_norm = [[x1 / cols, y1 / rows_dim, x2 / cols, y2 / rows_dim]]

        png = VINDR_PNG_DIR / f"{image_id}.png"
        if not png.exists():
            continue

        results.append({
            "question_id": qid,
            "original_question": first["original_question"],
            "paraphrases": [r["paraphrase"] for r in qrows],
            "ground_truth": str(first.get("ground_truth", "yes")).lower(),
            "image_path": str(png),
            "has_bbox": bbox_norm is not None,
            "bbox_xyxy": bbox_norm,
            "finding_label": first.get("gt_finding", ""),
        })

    if max_questions and max_questions < len(results):
        rng = random.Random(seed)
        results = rng.sample(results, max_questions)
    return results
