"""Test công khai cho CP5: trộn cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và lỗi B4."""
from __future__ import annotations

import numpy as np
import pytest

from lib.model import train_detector_head
from starter import audit, curation, label_trust, mixing, sim_adapt


def test_b4_expected_calibration_error_bin_weighted():
    yt = np.ones(10, dtype=int)
    yp = np.array([0.85] * 9 + [0.05], dtype=float)
    assert mixing.expected_calibration_error(yt, yp, n_bins=10) == pytest.approx(0.23, abs=1e-5)


def test_make_same_budget_mix_preserves_total_weight():
    rX, ry = np.ones((80, 4)), np.zeros(80, dtype=int)
    sX, sy = np.ones((200, 4)), np.ones(200, dtype=int)
    Xm, ym, wm = mixing.make_same_budget_mix(rX, ry, sX, sy, alpha=0.25)
    assert Xm.shape == (280, 4) and len(ym) == 280
    assert float(np.sum(wm)) == pytest.approx(80.0)
    assert float(np.sum(wm[:80])) == pytest.approx(60.0)
    assert float(np.sum(wm[80:])) == pytest.approx(20.0)

    with pytest.raises(ValueError):
        mixing.make_same_budget_mix(rX, ry, sX, sy, alpha=1.2)


def test_select_mix_ratio_f1_guardrail_and_threshold_calibration():
    rows = [
        {"alpha": 0.0, "day_clear_f1": 0.960, "day_clear_recall": 0.960, "night_rain_recall": 0.30},
        {"alpha": 0.2, "day_clear_f1": 0.952, "day_clear_recall": 0.952, "night_rain_recall": 0.82},
        {"alpha": 0.4, "day_clear_f1": 0.945, "day_clear_recall": 0.948, "night_rain_recall": 0.82},
        {"alpha": 0.85, "day_clear_f1": 0.800, "day_clear_recall": 0.965, "night_rain_recall": 0.95},
    ]
    sel = mixing.select_mix_ratio(rows, max_day_drop=0.02)
    assert sel["selected_alpha"] == pytest.approx(0.2)
    assert sel["rejected_alphas"] == [0.85]

    yt = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    yp = np.array([0.42, 0.35, 0.10, 0.12, 0.55, 0.62, 0.48, 0.20])
    sl = np.array([0, 0, 0, 0, 3, 3, 3, 3])
    cal = mixing.calibrate_decision_threshold(yt, yp, sl, max_day_fpr=0.05)
    assert cal["threshold"] == pytest.approx(0.45)
    assert cal["day_clear_fpr"] <= 0.05


def test_full_curation_and_mixing_on_p1(p1_pack):
    R, G, S = p1_pack.real, p1_pack.gen, p1_pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    tk, _ = label_trust.filter_label_trust(G)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
    cur_X = np.vstack([G["emb"][gk], sim_dr])
    cur_y = np.concatenate([G["label"][gk], csy])

    rows = []
    for a in (0.0, 0.15, 0.30, 0.45, 0.65, 0.85):
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        mh = train_detector_head(Xm, ym, wm)
        sm = audit.slice_metrics(y_va, mh.predict_proba(X_va), sl_va)
        rows.append({
            "alpha": a,
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
        })
    sel = mixing.select_mix_ratio(rows, max_day_drop=0.035)
    assert 0.0 < sel["selected_alpha"] < 0.85
    assert sel["selected_night_rain_recall"] >= rows[0]["night_rain_recall"] + 0.25
    assert sel["selected_day_clear_f1"] + 1e-9 >= rows[0]["day_clear_f1"] - 0.035
