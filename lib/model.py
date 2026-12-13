"""Bộ phân loại head nhẹ trên đặc trưng backbone cố định (cho sẵn, tất định 100%).

Dùng hồi quy logistic phạt L2 giải bằng Newton-IRLS cố định bước trên mẫu có trọng số,
đóng vai trò detection/classification head để mọi thí nghiệm A/B cùng ngân sách chạy < 5 ms trên CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class DetectorHead:
    w: np.ndarray
    b: float

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        z = np.clip(X @ self.w + self.b, -35.0, 35.0)
        return 1.0 / (1.0 + np.exp(-z))

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def train_detector_head(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    l2_reg: float = 3.5,
    n_iter: int = 14,
) -> DetectorHead:
    """Huấn luyện tất định head phân loại nhị phân với tổng ngân sách trọng số cho trước."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, d = X.shape
    if sample_weight is None:
        w_s = np.ones(n, dtype=float)
    else:
        w_s = np.maximum(np.asarray(sample_weight, dtype=float).ravel(), 0.0)
    if w_s.sum() <= 0:
        return DetectorHead(w=np.zeros(d, dtype=float), b=0.0)

    Xb = np.column_stack([X, np.ones(n, dtype=float)])
    reg = np.diag([l2_reg] * d + [1e-4])
    theta = np.zeros(d + 1, dtype=float)

    for _ in range(n_iter):
        z = np.clip(Xb @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        r = np.maximum(p * (1.0 - p), 1e-5)
        grad = Xb.T @ (w_s * (p - y)) + reg @ theta
        H = (Xb.T * (w_s * r)) @ Xb + reg
        step = np.linalg.solve(H, grad)
        theta -= step
        if float(np.max(np.abs(step))) < 1e-7:
            break

    return DetectorHead(w=theta[:d].copy(), b=float(theta[d]))
