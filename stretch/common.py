"""Phần dùng chung cho ST1 và ST2: nạp dữ liệu, dựng kho tổng hợp và quét alpha giống run.py all."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))

from lib.io import load_pack  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

ALPHAS = (0.0, 0.10, 0.20, 0.30, 0.45, 0.65, 0.85)
MAX_DAY_DROP = 0.04
OUT = LAB / "stretch" / "results"


def load(data_dir: str | None = None):
    pack = load_pack(Path(data_dir) if data_dir else LAB / "data" / "my_data")
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    split = {
        "X_tr": R["emb"][~hv], "y_tr": R["label"][~hv],
        "X_va": R["emb"][hv], "y_va": R["label"][hv], "sl_va": R["slice_id"][hv],
    }
    return pack, split


def adapted_sim(pack):
    S, R = pack.sim, pack.real
    sX, sy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gap = sim_adapt.estimate_real_gap(sX, R["unlabeled_night_rain_emb"])
    return sim_adapt.apply_targeted_dr(sX, gap, seed=12), sy


def curated_gen_mask(pack, split, min_iou=0.60, min_score=0.55):
    keep, _ = label_trust.filter_label_trust(pack.gen, min_iou=min_iou, min_score=min_score)
    keep, _ = curation.dedup_and_decontaminate(pack.gen["emb"], keep, split["X_va"])
    return keep


def sweep(split, syn_X, syn_y):
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(split["X_tr"], split["y_tr"], syn_X, syn_y, a)
        head = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(split["y_va"], head.predict_proba(split["X_va"]), split["sl_va"])
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
        })
    return rows, mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
