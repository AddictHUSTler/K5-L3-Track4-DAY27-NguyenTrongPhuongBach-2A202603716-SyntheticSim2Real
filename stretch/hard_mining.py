"""ST2: giữ 50 % mẫu tổng hợp gần biên quyết định của det-v1 nhất, so với chọn ngẫu nhiên 50 % ở cùng ngân sách.

Chạy: python stretch/hard_mining.py [--data tests/fixtures/P1]
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from common import ALPHAS, OUT, adapted_sim, curated_gen_mask, load, sweep  # noqa: E402
from lib.io import write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402

RANDOM_SEEDS = range(5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    args = ap.parse_args()

    pack, split = load(args.data)
    keep = curated_gen_mask(pack, split)
    sim_X, sim_y = adapted_sim(pack)
    pool_X = np.vstack([pack.gen["emb"][keep], sim_X])
    pool_y = np.concatenate([pack.gen["label"][keep], sim_y])
    k = len(pool_y) // 2

    v1 = train_detector_head(split["X_tr"], split["y_tr"])
    margin = np.abs(v1.predict_proba(pool_X) - 0.5)
    hard_idx = np.argsort(margin, kind="stable")[:k]
    hard_rows, hard_sel = sweep(split, pool_X[hard_idx], pool_y[hard_idx])

    rand_runs = []
    for s in RANDOM_SEEDS:
        idx = np.random.default_rng(s).choice(len(pool_y), size=k, replace=False)
        rand_runs.append(sweep(split, pool_X[idx], pool_y[idx]))
    keys = ("night_rain_recall", "day_clear_recall", "day_clear_f1")
    rand_rows = [{"alpha": a, **{m: float(np.mean([r[0][i][m] for r in rand_runs])) for m in keys}}
                 for i, a in enumerate(ALPHAS)]
    full_rows, full_sel = sweep(split, pool_X, pool_y)

    out = {
        "data": str(pack.path.name),
        "pool_size": int(len(pool_y)),
        "budget_k": int(k),
        "hard_pos_ratio": float(pool_y[hard_idx].mean()),
        "pool_pos_ratio": float(pool_y.mean()),
        "hard_mining": {"sweep": hard_rows, "selection": hard_sel},
        "random_mean_of_5": {"sweep": rand_rows,
                             "selected_alpha_per_seed": [r[1]["selected_alpha"] for r in rand_runs],
                             "selected_night_rain_recall_per_seed": [r[1]["selected_night_rain_recall"]
                                                                     for r in rand_runs]},
        "full_pool_reference": {"sweep": full_rows, "selection": full_sel},
    }
    write_json(OUT / f"st2_hard_mining_{pack.path.name}.json", out)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for rows, label, style in ((hard_rows, "hard-mining 50%", "o-"), (rand_rows, "random 50% (mean 5 seeds)", "s--"),
                               (full_rows, "full pool", ":")):
        a = [r["alpha"] for r in rows]
        axes[0].plot(a, [r["night_rain_recall"] for r in rows], style, label=label)
        axes[1].plot(a, [r["day_clear_f1"] for r in rows], style, label=label)
    base_f1 = full_rows[0]["day_clear_f1"]
    axes[1].axhline(base_f1 - 0.04, color="grey", lw=0.8, label="guard (base - 0.04)")
    axes[0].set(title="night_rain recall", xlabel="alpha")
    axes[1].set(title="day_clear F1", xlabel="alpha")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"st2_hard_mining_{pack.path.name}.png", dpi=110)

    print(f"pool={len(pool_y)}, k={k}, pos ratio hard={pool_y[hard_idx].mean():.2f} vs pool={pool_y.mean():.2f}")
    print("alpha | NR hard / rand | DC F1 hard / rand")
    for h, r in zip(hard_rows, rand_rows):
        print(f"{h['alpha']:.2f}  | {h['night_rain_recall']:.3f} / {r['night_rain_recall']:.3f} | "
              f"{h['day_clear_f1']:.3f} / {r['day_clear_f1']:.3f}")
    print(f"alpha* hard={hard_sel['selected_alpha']} (NR {hard_sel['selected_night_rain_recall']:.3f}); "
          f"rand per seed={out['random_mean_of_5']['selected_alpha_per_seed']} "
          f"(NR {out['random_mean_of_5']['selected_night_rain_recall_per_seed']})")


if __name__ == "__main__":
    main()
