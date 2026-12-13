"""Test công khai cho CP4: ước lượng khoảng cách Sim-to-Real, Targeted DR và sửa lỗi B3."""
from __future__ import annotations

import numpy as np
import pytest

from lib.model import train_detector_head
from starter import sim_adapt


def test_b3_channel_mean_std_per_channel():
    X = np.array([[0.0, 100.0, 5.0], [2.0, 200.0, 5.0], [4.0, 300.0, 5.0]])
    mean, std = sim_adapt.channel_mean_std(X)
    assert mean.shape == (3,) and std.shape == (3,)
    assert np.allclose(mean, [2.0, 200.0, 5.0], atol=1e-6)
    assert std[1] > 50.0 and std[2] == pytest.approx(1e-6, abs=1e-7)


def test_sanitize_sim_pool_removes_glitches(p1_pack):
    S = p1_pack.sim
    clean_X, clean_y, stats = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    assert stats["dropped_nonfinite"] >= 4 and stats["dropped_outlier"] >= 2
    assert np.all(np.isfinite(clean_X))
    assert float(np.max(np.abs(clean_X))) <= 20.0
    assert len(clean_X) == len(clean_y) == stats["kept"]


def test_estimate_gap_and_targeted_dr_bridges_sim_on_p1(p1_pack):
    R, S = p1_pack.real, p1_pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    clean_X, clean_y, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(clean_X, R["unlabeled_night_rain_emb"])
    assert 0.10 <= gs["dropout_p"] <= 0.35
    assert gs["mean_l2_gap"] > 2.0

    sim_dr = sim_adapt.apply_targeted_dr(clean_X, gs, seed=42)
    assert sim_dr.shape == clean_X.shape
    # Tỷ lệ phần tử bằng 0 sau Targeted DR phải xấp xỉ dropout_p
    assert abs(float(np.mean(np.abs(sim_dr) <= 1e-8)) - gs["dropout_p"]) <= 0.04

    n_r = float(len(y_tr))
    w = np.concatenate([np.full(len(y_tr), 0.65), np.full(len(clean_y), 0.35 * n_r / len(clean_y))])
    m_raw = train_detector_head(np.vstack([X_tr, clean_X]), np.concatenate([y_tr, clean_y]), w)
    m_dr = train_detector_head(np.vstack([X_tr, sim_dr]), np.concatenate([y_tr, clean_y]), w)

    nr_mask = (sl_va == 3) & (y_va == 1)
    rec_raw = float(np.mean(m_raw.predict_proba(X_va[nr_mask]) >= 0.5))
    rec_dr = float(np.mean(m_dr.predict_proba(X_va[nr_mask]) >= 0.5))
    assert rec_dr >= rec_raw + 0.25, f"Targeted DR ({rec_dr:.2f}) phải vượt Sim gốc ({rec_raw:.2f}) ít nhất +0.25"
