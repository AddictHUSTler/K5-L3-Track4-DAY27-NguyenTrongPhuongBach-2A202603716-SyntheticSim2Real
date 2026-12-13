"""Test công khai cho CP1: kiểm toán theo lát cắt, rò rỉ cảnh và sửa lỗi B1."""
from __future__ import annotations

import numpy as np
import pytest

from lib.model import train_detector_head
from starter import audit


def test_b1_optimism_gap_sign():
    # Bản chia sai theo khung (0.72) cao hơn bản chia đúng theo cảnh (0.42) -> độ thổi phồng dương +0.30
    assert audit.optimism_gap(0.42, 0.72) == pytest.approx(0.30, abs=1e-6)
    assert audit.optimism_gap(0.80, 0.75) == pytest.approx(-0.05, abs=1e-6)


def test_slice_metrics_per_slice_and_macro():
    y_true = np.array([1, 1, 0, 0, 1, 1, 1, 1])
    y_score = np.array([0.9, 0.8, 0.1, 0.2, 0.7, 0.2, 0.1, 0.3])
    slices = np.array([0, 0, 0, 0, 3, 3, 3, 3])
    res = audit.slice_metrics(y_true, y_score, slices, threshold=0.5)
    assert res["per_slice"]["day_clear"]["recall"] == pytest.approx(1.0)
    assert res["per_slice"]["night_rain"]["recall"] == pytest.approx(0.25)
    assert res["per_slice"]["day_occluded"]["count"] == 0
    assert res["macro_recall"] == pytest.approx(0.625)


def test_check_scene_leakage_and_group_split(p1_pack):
    R = p1_pack.real
    hv = R["honest_val_mask"].astype(bool)
    lv = R["leaky_val_mask"].astype(bool)

    clean = audit.check_scene_leakage(R["scene_id"][~hv], R["scene_id"][hv])
    assert clean["has_leakage"] is False
    assert clean["shared_scene_count"] == 0

    leaky = audit.check_scene_leakage(R["scene_id"][~lv], R["scene_id"][lv])
    assert leaky["has_leakage"] is True
    assert leaky["leaked_val_ratio"] > 0.5

    val_mask = audit.group_scene_split(R["scene_id"], val_ratio=0.25, seed=11)
    check_custom = audit.check_scene_leakage(R["scene_id"][~val_mask], R["scene_id"][val_mask])
    assert check_custom["has_leakage"] is False
    assert 0.18 <= float(np.mean(val_mask)) <= 0.32


def test_p1_frame_leakage_inflates_night_rain(p1_pack):
    R = p1_pack.real
    hv, lv = R["honest_val_mask"].astype(bool), R["leaky_val_mask"].astype(bool)
    m_h = train_detector_head(R["emb"][~hv], R["label"][~hv])
    m_l = train_detector_head(R["emb"][~lv], R["label"][~lv])
    sm_h = audit.slice_metrics(R["label"][hv], m_h.predict_proba(R["emb"][hv]), R["slice_id"][hv])
    sm_l = audit.slice_metrics(R["label"][lv], m_l.predict_proba(R["emb"][lv]), R["slice_id"][lv])
    gap = audit.optimism_gap(sm_h["per_slice"]["night_rain"]["recall"], sm_l["per_slice"]["night_rain"]["recall"])
    assert gap > 0.10
