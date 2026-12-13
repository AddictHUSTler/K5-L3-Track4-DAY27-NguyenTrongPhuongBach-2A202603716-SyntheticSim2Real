"""Test công khai cho CP3: khử trùng lặp, khử rò rỉ tập kiểm định và cỡ mẫu hiệu dụng ESS."""
from __future__ import annotations

import numpy as np
import pytest

from starter import curation, label_trust


def test_cosine_sim_matrix_zero_safe():
    A = np.array([[1.0, 0.0], [0.0, 0.0]])
    B = np.array([[1.0, 1.0], [0.0, 2.0]])
    S = curation.cosine_sim_matrix(A, B)
    assert S.shape == (2, 2)
    assert S[0, 0] == pytest.approx(2.0 ** -0.5, abs=1e-6)
    assert S[1, 0] == pytest.approx(0.0, abs=1e-6)


def test_effective_sample_size_slide_example():
    # Ví dụ trên Slide 95: 1.000 quỹ đạo gốc, trong đó 20 ca hiếm được lặp lại ×10 lần (tổng 1.180 lượt)
    weights = np.array([1.0] * 980 + [10.0] * 20)
    assert curation.effective_sample_size(weights) == pytest.approx(1180.0 ** 2 / 2980.0, abs=1e-2)
    assert curation.effective_sample_size(np.zeros(4)) == 0.0


def test_dedup_and_decontaminate_on_p1(p1_pack):
    R, G = p1_pack.real, p1_pack.gen
    hv = R["honest_val_mask"].astype(bool)
    keep1, _ = label_trust.filter_label_trust(G)
    keep2, stats = curation.dedup_and_decontaminate(G["emb"], keep1, R["emb"][hv], dup_thresh=0.95, leak_thresh=0.95)
    assert stats["dropped_val_leak"] >= 10
    assert stats["dropped_duplicate"] >= 40
    assert stats["kept_final"] == int(np.sum(keep2))
    # Đảm bảo không còn mẫu nào rò rỉ sang tập kiểm định
    sim_to_val = curation.cosine_sim_matrix(G["emb"][keep2], R["emb"][hv])
    assert float(np.max(sim_to_val)) < 0.95


def test_select_informative_budget_balances_classes_and_uncertainty():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.50, 0.45, 0.98, 0.99, 0.51, 0.42, 0.02, 0.01])
    km = np.ones(8, dtype=bool)
    sel = curation.select_informative_budget(y, p, km, budget_k=4, min_class_ratio=0.50)
    assert int(np.sum(sel)) == 4
    assert int(np.sum(sel & (y == 1))) == 2 and int(np.sum(sel & (y == 0))) == 2
    assert np.array_equal(np.where(sel)[0], [0, 1, 4, 5])
