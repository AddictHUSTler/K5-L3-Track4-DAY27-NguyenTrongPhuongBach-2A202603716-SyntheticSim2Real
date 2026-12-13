"""Vẽ biểu đồ minh chứng cho lab t4d27."""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_slice_diagnosis(honest_metrics: dict, leaky_metrics: dict, out_path: Path) -> None:
    slices = ["day_clear", "day_occluded", "night_clear", "night_rain"]
    labels = ["Ban ngày\nquang", "Ban ngày\nkhuất", "Đêm\nquang", "Đêm mưa\n(mục tiêu)"]
    h_vals = [honest_metrics["per_slice"][s]["recall"] * 100 for s in slices]
    l_vals = [leaky_metrics["per_slice"][s]["recall"] * 100 for s in slices]

    x = np.arange(len(slices))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=130)
    ax.bar(x - width / 2, h_vals, width, label="Chia đúng theo cảnh (scene split)", color="#1f5aa6")
    ax.bar(x + width / 2, l_vals, width, label="Chia sai theo khung (frame leakage)", color="#e07a38")
    ax.set_ylabel("Recall phát hiện người/xe đạp (%)")
    ax.set_title("CP1 · Hiệu năng v1 theo lát cắt và ảo giác do rò rỉ khung liền kề")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_curation_funnel(funnel: dict, out_path: Path) -> None:
    stages = ["Tổng mẫu\nAI sinh", "Sau lọc\nLabel Trust", "Sau khử trùng\n& rò rỉ val"]
    counts = [funnel["raw_total"], funnel["after_label_trust"], funnel["after_dedup_decontam"]]
    colors = ["#7b8794", "#2e7d6b", "#1f5aa6"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.2, 3.9), dpi=130)
    bars = ax1.bar(stages, counts, color=colors, width=0.52)
    ax1.set_ylabel("Số mẫu giữ lại")
    ax1.set_title("CP2–CP3 · Phễu lọc dữ liệu AI sinh")
    for b, c in zip(bars, counts):
        ax1.text(b.get_x() + b.get_width() / 2, c + max(counts) * 0.02, str(c), ha="center", fontsize=9)
    ax1.set_ylim(0, max(counts) * 1.16)
    ax1.grid(axis="y", alpha=0.25)

    reasons = ["Thiếu vật\n(ảo giác)", "Lệch box\n(IoU thấp)", "Vật ma\nkhông nhãn", "Trùng lặp /\nrò rỉ val"]
    r_counts = [
        funnel["dropped_missing"],
        funnel["dropped_low_iou"],
        funnel["dropped_ghost"],
        funnel["dropped_dup_or_leak"],
    ]
    ax2.barh(reasons, r_counts, color="#c94a4a", height=0.5)
    ax2.set_xlabel("Số mẫu bị loại")
    ax2.set_title("Phân loại nguyên nhân bị loại")
    ax2.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_sim_adaptation(sim_ablation: dict, out_path: Path) -> None:
    modes = ["Chỉ dữ liệu\nthật (v1)", "+ Sim gốc\n(chưa DR)", "+ DR quá rộng\n(nhoè đặc trưng)", "+ Targeted DR\n(khớp log thật)"]
    keys = ["real_only", "raw_sim", "wide_dr", "targeted_dr"]
    nr = [sim_ablation[k]["night_rain_recall"] * 100 for k in keys]
    dc = [sim_ablation[k]["day_clear_recall"] * 100 for k in keys]

    x = np.arange(len(modes))
    w = 0.35
    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=130)
    ax.bar(x - w / 2, nr, w, label="Recall đêm mưa (mục tiêu)", color="#1f5aa6")
    ax.bar(x + w / 2, dc, w, label="Recall ban ngày (nhóm bảo vệ)", color="#3a9d5d")
    ax.set_xticks(x, modes)
    ax.set_ylabel("Recall trên tập kiểm định thật (%)")
    ax.set_ylim(0, 105)
    ax.set_title("CP4 · Thu hẹp Sim-to-Real Gap bằng Domain Randomization có mục tiêu")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_mixing_curve(sweep: list[dict], selected_alpha: float, max_day_drop: float, out_path: Path) -> None:
    alphas = [r["alpha"] * 100 for r in sweep]
    nr = [r["night_rain_recall"] * 100 for r in sweep]
    dc = [r["day_clear_recall"] * 100 for r in sweep]
    synth_eval = [r["corrupted_synth_test_recall"] * 100 for r in sweep]
    base_dc = dc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 4.1), dpi=130)
    ax1.plot(alphas, nr, "o-", color="#1f5aa6", lw=2, label="Đêm mưa (real val)")
    ax1.plot(alphas, synth_eval, "s--", color="#d97706", lw=1.6, label="Tập test trộn lẫn ảnh sinh (bẫy)")
    ax1.axvline(selected_alpha * 100, color="#111827", ls=":", lw=1.5, label=f"α* chọn = {selected_alpha*100:.0f}%")
    ax1.set_xlabel("Tỷ lệ dữ liệu tổng hợp sạch α (%)")
    ax1.set_ylabel("Recall (%)")
    ax1.set_title("CP5 · Hiệu quả cứu ca hiếm vs bẫy chấm trên ảnh sinh")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(alphas, dc, "o-", color="#2e7d6b", lw=2, label="Ban ngày (nhóm bảo vệ)")
    ax2.axhline(base_dc - max_day_drop * 100, color="#c94a4a", ls="--", lw=1.5,
                label=f"Ngưỡng bảo vệ (−{max_day_drop*100:.1f} điểm %)")
    ax2.axvline(selected_alpha * 100, color="#111827", ls=":", lw=1.5)
    ax2.set_xlabel("Tỷ lệ dữ liệu tổng hợp sạch α (%)")
    ax2.set_ylabel("Recall ban ngày (%)")
    ax2.set_title("Ràng buộc bảo vệ nhóm ban ngày")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
