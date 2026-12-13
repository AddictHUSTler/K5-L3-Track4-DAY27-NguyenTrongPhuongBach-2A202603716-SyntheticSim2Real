"""Test công khai cho CP2: cổng kiểm chứng độ tin cậy nhãn (Label Trust) và sửa lỗi B2."""
from __future__ import annotations

import numpy as np
import pytest

from starter import label_trust


def test_b2_box_area_degenerate_and_negative():
    boxes = np.array([
        [10.0, 20.0, 30.0, 50.0],   # 20 x 30 = 600
        [30.0, 50.0, 10.0, 20.0],   # x2 < x1 và y2 < y1 -> phải bằng 0.0, không phải +600!
        [-1.0, -1.0, -1.0, -1.0],   # hộp rỗng -> 0.0
    ])
    areas = label_trust.box_area(boxes)
    assert np.allclose(areas, [600.0, 0.0, 0.0], atol=1e-6)


def test_box_iou_disjoint_and_overlap():
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30], [-1, -1, -1, -1]], dtype=float)
    ious = label_trust.box_iou(a, b)
    assert np.allclose(ious, [1.0 / 3.0, 0.0, 0.0], atol=1e-5)


def test_filter_label_trust_priority_and_p1_audit(p1_pack):
    G = p1_pack.gen
    keep, rep = label_trust.filter_label_trust(G, min_iou=0.60, min_score=0.55, max_ghosts=0)
    assert rep["total"] == len(G["label"])
    assert rep["kept"] + rep["dropped_missing"] + rep["dropped_low_iou"] + rep["dropped_ghost"] == rep["total"]
    assert rep["dropped_missing"] > 20 and rep["dropped_low_iou"] > 20 and rep["dropped_ghost"] > 20

    aq = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
    assert aq["clean_precision_kept"] >= 0.95
    assert aq["dirty_rejection_recall"] >= 0.90
