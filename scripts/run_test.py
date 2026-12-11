"""Final evaluation on the BSDS500 test split, using the frozen parameters.

Usage: python scripts/run_test.py
Each configuration is saved separately, so an interrupted run can be resumed.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src import dataset, experiment, utils


def main():
    params = json.load(open("configs/selected_params.json"))
    seed, k = params["seed"], params["k"]
    utils.set_global_seed(seed)
    test_ids = dataset.list_image_ids("test")          # all 200 test images
    out_dir = Path("results/test")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"test images: {len(test_ids)}, k={k}, seed={seed}", flush=True)

    summary_rows = []
    for method in ["kmeans", "gmm", "agglomerative"]:
        for use_position in (False, True):
            lam = params["lambda"][method] if use_position else 0.0
            name = f"{method}_{'color_position' if use_position else 'color_only'}"
            csv_path = out_dir / f"{name}.csv"
            if csv_path.exists():
                df, status = pd.read_csv(csv_path), "loaded"
            else:
                df = experiment.run_setting("test", test_ids, method, k,
                                            use_position, lam, seed, allow_test=True)
                df.to_csv(csv_path, index=False)
                status = "computed"
            n = len(df)
            summary_rows.append({
                "method": method,
                "features": "color+position" if use_position else "color-only",
                "lambda": lam,
                "mIoU": df.miou.mean(), "mIoU_sd": df.miou.std(),
                "ARI": df.ari.mean(), "ARI_sd": df.ari.std(),
                "boundary_F": df.boundary_f.mean(), "boundary_F_sd": df.boundary_f.std(),
                "sec_per_image": df.seconds.mean(),
                "regions": df.n_regions.mean(),
                "n_images": n,
            })
            print(f"{name:28s} ({status}) mIoU={df.miou.mean():.3f} "
                  f"ARI={df.ari.mean():.3f} F={df.boundary_f.mean():.3f} "
                  f"time={df.seconds.mean():.2f}s regions={df.n_regions.mean():.2f}",
                  flush=True)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("saved results/test/summary.csv")


if __name__ == "__main__":
    main()
