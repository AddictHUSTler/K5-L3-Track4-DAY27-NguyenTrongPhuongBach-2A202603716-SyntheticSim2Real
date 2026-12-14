"""ST1: chọn min_iou, min_score từ 60 mẫu kiểm tay thay vì đặt cố định, rồi đo ảnh hưởng lên CP5.

Chạy: python stretch/tune_trust.py [--data tests/fixtures/P1]
"""
from __future__ import annotations

import argparse

import numpy as np

from common import OUT, adapted_sim, curated_gen_mask, load, sweep
from lib.io import write_json
from starter import label_trust

IOU_GRID = np.round(np.arange(0.30, 0.91, 0.05), 2)
SCORE_GRID = np.round(np.arange(0.30, 0.91, 0.05), 2)
MIN_PRECISION = 0.98


def tune(G):
    grid = []
    for iou in IOU_GRID:
        for score in SCORE_GRID:
            keep, rep = label_trust.filter_label_trust(G, min_iou=float(iou), min_score=float(score))
            q = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            grid.append({"min_iou": float(iou), "min_score": float(score), "kept": rep["kept"],
                         "kept_in_audit": q["kept_in_audit"], "clean_precision_kept": q["clean_precision_kept"]})
    ok = [g for g in grid if g["kept_in_audit"] > 0 and g["clean_precision_kept"] >= MIN_PRECISION]
    # Giữ nhiều mẫu nhất. Thường có cả một vùng ngưỡng cho cùng kết quả: lấy điểm gần tâm vùng đó
    # để có biên an toàn ở cả hai phía khi gặp dữ liệu chưa kiểm tay.
    top = max(g["kept"] for g in ok)
    plateau = [g for g in ok if g["kept"] == top]
    c_iou = float(np.mean([g["min_iou"] for g in plateau]))
    c_score = float(np.mean([g["min_score"] for g in plateau]))
    best = min(plateau, key=lambda g: (g["min_iou"] - c_iou) ** 2 + (g["min_score"] - c_score) ** 2)
    best = {**best, "plateau_size": len(plateau),
            "plateau_iou_range": [min(g["min_iou"] for g in plateau), max(g["min_iou"] for g in plateau)],
            "plateau_score_range": [min(g["min_score"] for g in plateau), max(g["min_score"] for g in plateau)]}
    return best, grid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    args = ap.parse_args()

    pack, split = load(args.data)
    best, grid = tune(pack.gen)
    sim_X, sim_y = adapted_sim(pack)

    def run(min_iou, min_score):
        keep = curated_gen_mask(pack, split, min_iou, min_score)
        X = np.vstack([pack.gen["emb"][keep], sim_X])
        y = np.concatenate([pack.gen["label"][keep], sim_y])
        rows, sel = sweep(split, X, y)
        return {"min_iou": min_iou, "min_score": min_score, "curated_gen": int(keep.sum()),
                "selected_alpha": sel["selected_alpha"],
                "night_rain_recall": sel["selected_night_rain_recall"],
                "day_clear_f1": sel["selected_day_clear_f1"], "sweep": rows}

    fixed = run(0.60, 0.55)
    tuned = run(best["min_iou"], best["min_score"])
    out = {
        "data": str(pack.path.name),
        "min_precision": MIN_PRECISION,
        "best": best,
        "fixed_default": fixed,
        "tuned": tuned,
        "night_rain_recall_delta": tuned["night_rain_recall"] - fixed["night_rain_recall"],
        "grid": grid,
    }
    write_json(OUT / f"st1_tune_trust_{pack.path.name}.json", out)
    print(f"best: min_iou={best['min_iou']}, min_score={best['min_score']}, kept={best['kept']}, "
          f"audit_prec={best['clean_precision_kept']:.3f}")
    for name, r in (("fixed", fixed), ("tuned", tuned)):
        print(f"{name}: gen kept={r['curated_gen']}, alpha*={r['selected_alpha']}, "
              f"NR recall={r['night_rain_recall']:.3f}, DC F1={r['day_clear_f1']:.3f}")


if __name__ == "__main__":
    main()
