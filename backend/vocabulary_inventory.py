"""
Phase 3: Complete ISL Vocabulary Inventory Builder.

Distinguishes strictly between:
  1. Documented signs across researched online lexicons & corpora (ISLRTC, FDMSE, CISLR, INCLUDE-263, etc.)
  2. Accessible downloaded signs actually verified locally inside `data/raw/` & `dataset/collected/`
  3. Successfully landmark-extracted / processed signs in `data/processed/`
  4. Signs actually present in the trained & approved model(s).

Never conflates dictionary word counts with trained classifier classes.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from backend.collect_data import get_dataset_summary
from backend.config import (
    BASE_DIR,
    COLLECTED_DATA_DIR,
    ISL_GESTURE_CATALOG,
    LABEL_MAP_FILE,
    SAVED_MODEL_DIR,
    is_reject_label,
)
from backend.dataset_downloader import DATA_METADATA_DIR, DATA_PROCESSED_DIR, DATA_RAW_DIR

EXTENDED_ISL_DICTIONARY_CATEGORIES: List[str] = [
    "ISL Alphabet",
    "Numbers",
    "Greetings",
    "Common Responses",
    "Family",
    "Food and Drinks",
    "Education",
    "Everyday Activities",
    "Emotions",
    "Directions",
    "Time and Dates",
    "Places",
    "Relationships",
    "Common Questions",
    "Common Actions",
    "Health-Related",
    "Clothes & Colours",
    "Nature & Society",
]


def _normalize_include_label(raw_label: str) -> str:
    """Turn e.g. '48. Hello' or '16. train ticket' into clean normalized token 'HELLO' / 'TRAIN_TICKET'."""
    text = str(raw_label or "").strip()
    if "." in text:
        prefix, rest = text.split(".", 1)
        if prefix.strip().isdigit() or prefix.strip().lower() == "ex":
            text = rest.strip()
    cleaned = text.upper().replace("(", "").replace(")", "").replace("/", "_")
    cleaned = "_".join(part for part in cleaned.replace("-", " ").split() if part)
    if cleaned in ("THANK_YOU", "THANKYOU"):
        return "THANK_YOU"
    return cleaned


def build_vocabulary_inventory() -> Dict[str, Any]:
    """Scan local downloaded raw sources, processed splits, and trained models cleanly."""
    DATA_METADATA_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Signa native collected classes
    native_counts = get_dataset_summary(COLLECTED_DATA_DIR)
    accessible_dynamic: Dict[str, Dict[str, Any]] = {}
    for lbl, cnt in native_counts.items():
        accessible_dynamic[lbl] = {
            "label": lbl,
            "sources": ["signa_native_webcam"],
            "raw_samples": int(cnt),
            "category": "Core & Local Collected",
            "modality": "dynamic_sequence",
        }

    # 2. Downloaded INCLUDE-50 Holistic landmarks (`data/raw/include50_rtislt/`)
    inc_manifest = DATA_RAW_DIR / "include50_rtislt" / "extracted" / "RTISLT-main" / "data" / "include" / "metadata" / "include50_manifest.csv"
    if inc_manifest.exists():
        df = pd.read_csv(inc_manifest)
        for (cat, raw_lbl), grp in df.groupby(["parent_label", "label"]):
            norm = _normalize_include_label(raw_lbl)
            entry = accessible_dynamic.setdefault(
                norm,
                {
                    "label": norm,
                    "sources": [],
                    "raw_samples": 0,
                    "category": str(cat),
                    "modality": "dynamic_sequence",
                },
            )
            if "include50_rtislt" not in entry["sources"]:
                entry["sources"].append("include50_rtislt")
            entry["raw_samples"] += int(len(grp))
            entry["include_original_label"] = str(raw_lbl)

    # 2b. Downloaded INCLUDE CC-BY-4.0 daily-word videos (`data/raw/include_hf_ccby/`)
    hf_inc_manifest = DATA_RAW_DIR / "include_hf_ccby" / "manifest.json"
    if hf_inc_manifest.exists():
        for item in json.loads(hf_inc_manifest.read_text(encoding="utf-8")):
            w = str(item["word"]).strip().upper()
            entry = accessible_dynamic.setdefault(
                w,
                {
                    "label": w,
                    "sources": [],
                    "raw_samples": 0,
                    "category": "Daily Living & Places",
                    "modality": "dynamic_sequence",
                },
            )
            if "include_hf_ccby" not in entry["sources"]:
                entry["sources"].append("include_hf_ccby")
            entry["raw_samples"] += 1

    # 3. Static Alphabet Datasets (`realsign62` & `ayesha_isl_alpha`)
    accessible_static: Dict[str, Dict[str, Any]] = {}
    rs_train = DATA_RAW_DIR / "realsign62" / "extracted" / "Training"
    if not rs_train.exists():
        # Check nested folder name if extracted with subfolder
        for cand in (DATA_RAW_DIR / "realsign62" / "extracted").glob("**/Training"):
            rs_train = cand
            break
    if rs_train.exists():
        for cls_dir in sorted(p for p in rs_train.iterdir() if p.is_dir()):
            lbl = cls_dir.name.strip().upper()
            test_dir = rs_train.parent / "Testing" / cls_dir.name
            n_tr = len([f for f in cls_dir.glob("*") if f.is_file()])
            n_te = len([f for f in test_dir.glob("*") if f.is_file()]) if test_dir.exists() else 0
            accessible_static[lbl] = {
                "label": lbl,
                "sources": ["realsign62"],
                "raw_samples": n_tr + n_te,
                "category": "ISL Alphabet",
                "modality": "static_image",
            }

    ayesha_dir = DATA_RAW_DIR / "ayesha_isl_alpha" / "extracted"
    if ayesha_dir.exists():
        # Inspect single-character A-Z/0-9 image folders
        for p in sorted(ayesha_dir.rglob("*")):
            if p.is_dir() and len(p.name) <= 2 and p.name.isalnum():
                imgs = [f for f in p.iterdir() if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")]
                if len(imgs) >= 10:
                    lbl = p.name.upper()
                    entry = accessible_static.setdefault(
                        lbl,
                        {
                            "label": lbl,
                            "sources": [],
                            "raw_samples": 0,
                            "category": "ISL Alphabet",
                            "modality": "static_image",
                        },
                    )
                    if "ayesha_isl_alpha" not in entry["sources"]:
                        entry["sources"].append("ayesha_isl_alpha")
                    entry["raw_samples"] += len(imgs)

    # 4. Processed landmarks/sequences counts
    processed_dynamic_classes: List[str] = []
    for cand_sum in (
        DATA_PROCESSED_DIR / "seq_stage4_full52" / "dynamic_summary.json",
        DATA_PROCESSED_DIR / "sequences" / "dynamic_summary.json",
    ):
        if cand_sum.exists():
            processed_dynamic_classes = json.loads(cand_sum.read_text(encoding="utf-8")).get("class_names", [])
            break

    processed_static_classes: List[str] = []
    stat_summary = DATA_PROCESSED_DIR / "landmarks" / "static_summary.json"
    if stat_summary.exists():
        processed_static_classes = json.loads(stat_summary.read_text(encoding="utf-8")).get("class_names", [])

    # 5. Currently Trained Active & Static Models
    active_dyn_classes: List[str] = []
    if LABEL_MAP_FILE.exists():
        active_dyn_classes = [
            c
            for c in json.loads(LABEL_MAP_FILE.read_text(encoding="utf-8")).get("class_names", [])
            if not is_reject_label(c)
        ]

    static_model_lmap = SAVED_MODEL_DIR / "static_label_map.json"
    active_stat_classes: List[str] = []
    if static_model_lmap.exists():
        active_stat_classes = [
            c
            for c in json.loads(static_model_lmap.read_text(encoding="utf-8")).get("class_names", [])
            if not is_reject_label(c)
        ]

    catalog_labels = [str(x["label"]) for x in ISL_GESTURE_CATALOG]
    all_trained = sorted(set(active_dyn_classes) | set(active_stat_classes))
    needing_samples = [
        lbl
        for lbl in catalog_labels
        if lbl not in accessible_dynamic and lbl not in accessible_static
    ]

    inventory = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dictionary_categories_target": EXTENDED_ISL_DICTIONARY_CATEGORIES,
        "external_documented_reference_counts": {
            "ISLRTC_Official_Lexicon": "10,000+ documented lexical signs (viewing reference only; not downloaded)",
            "Exploration_Lab_CISLR": "~4,700 documented word classes (gated HuggingFace; not downloaded)",
            "FDMSE_ISL_Corpus": "2,002 isolated words (institutional approval required; not downloaded)",
            "AI4Bharat_INCLUDE_Full": "263 documented word signs across 15 categories (CC BY 4.0 Zenodo archives)",
            "INCLUDE_50_Subset": "50 dynamic ISL word classes (accessible & downloaded via RTISLT/INCLUDE-50)",
            "RealSign62_ISL_Alphabets": "26 fingerspelled ISL A-Z classes (CC0-1.0)",
        },
        "funnel_counts": {
            "catalog_and_downloaded_documented_total": len(set(catalog_labels) | set(accessible_dynamic) | set(accessible_static)),
            "accessible_downloaded_dynamic_classes": len(accessible_dynamic),
            "accessible_downloaded_static_classes": len(accessible_static),
            "accessible_downloaded_total_unique_classes": len(set(accessible_dynamic) | set(accessible_static)),
            "processed_dynamic_classes": len(processed_dynamic_classes),
            "processed_static_classes": len(processed_static_classes),
            "trained_active_dynamic_classes": len(active_dyn_classes),
            "trained_active_static_classes": len(active_stat_classes),
            "trained_total_unique_classes": len(all_trained),
            "catalog_signs_needing_recordings": len(needing_samples),
        },
        "trained_dynamic_classes": active_dyn_classes,
        "trained_static_classes": active_stat_classes,
        "accessible_dynamic_signs": accessible_dynamic,
        "accessible_static_signs": accessible_static,
        "signs_requiring_additional_recordings": needing_samples,
    }
    (DATA_METADATA_DIR / "vocabulary_inventory.json").write_text(
        json.dumps(inventory, indent=2), encoding="utf-8"
    )
    return inventory


if __name__ == "__main__":
    inv = build_vocabulary_inventory()
    print(json.dumps(inv["funnel_counts"], indent=2))
