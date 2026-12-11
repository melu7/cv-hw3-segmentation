"""Paired comparisons and results table from saved test-set scores (no re-running)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

OUT = Path("results/test")
METRICS = {"miou": "mIoU", "ari": "ARI", "boundary_f": "Boundary F"}
CONFIGS = ["kmeans_color_only", "kmeans_color_position",
           "gmm_color_only", "gmm_color_position",
           "agglomerative_color_only", "agglomerative_color_position"]
N_BOOT, SEED = 10000, 42


def load(name):
    return pd.read_csv(OUT / f"{name}.csv").sort_values("image_id").reset_index(drop=True)


def bootstrap_ci(diff, rng):
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def main():
    data = {name: load(name) for name in CONFIGS}
    ids = data[CONFIGS[0]].image_id
    assert all((d.image_id == ids).all() for d in data.values()), "image IDs differ"
    rng = np.random.default_rng(SEED)

    # Main table: mean +- standard deviation over the test images
    rows = []
    for name in CONFIGS:
        d = data[name]
        method, features = name.split("_", 1)
        rows.append({
            "method": method, "features": {"color_only": "color-only", "color_position": "color+position"}[features],
            "lambda": d.spatial_weight.iloc[0],
            "mIoU": f"{d.miou.mean():.3f} ± {d.miou.std():.3f}",
            "ARI": f"{d.ari.mean():.3f} ± {d.ari.std():.3f}",
            "Boundary F": f"{d.boundary_f.mean():.3f} ± {d.boundary_f.std():.3f}",
            "sec/image": round(d.seconds.mean(), 2),
            "regions": round(d.n_regions.mean(), 2),
            "images": len(d)})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "results_table.csv", index=False)
    print(table.to_string(index=False))

    # Paired comparisons: (A, B) means A minus B
    pairs = [(f"{m}_color_position", f"{m}_color_only") for m in ("kmeans", "gmm", "agglomerative")]
    for feats in ("color_only", "color_position"):
        pairs += [(f"gmm_{feats}", f"kmeans_{feats}"),
                  (f"agglomerative_{feats}", f"kmeans_{feats}"),
                  (f"gmm_{feats}", f"agglomerative_{feats}")]
    rows = []
    for a, b in pairs:
        for col, label in METRICS.items():
            diff = (data[a][col] - data[b][col]).to_numpy()
            lo, hi = bootstrap_ci(diff, rng)
            rows.append({"A": a, "B": b, "metric": label,
                         "mean_diff": round(diff.mean(), 4),
                         "ci95_low": round(lo, 4), "ci95_high": round(hi, 4),
                         "excludes_0": bool(lo > 0 or hi < 0),
                         "A_wins_%": round(100 * (diff > 0).mean(), 1)})
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "paired_comparisons.csv", index=False)
    print()
    print(paired.to_string(index=False))


if __name__ == "__main__":
    main()
