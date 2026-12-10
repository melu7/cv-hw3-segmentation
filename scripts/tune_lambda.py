"""Choose the spatial weight lambda for one method, using validation images only.

Usage: python scripts/tune_lambda.py --method kmeans --k 3
Results are saved per lambda, so an interrupted run can be resumed.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import experiment, utils


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", required=True,
                        choices=["kmeans", "gmm", "agglomerative"])
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--lambdas", type=float, nargs="+", default=None,
                        help="extra lambda values added to the grid in the config")
    args = parser.parse_args()

    cfg = experiment.load_config()
    utils.set_global_seed(cfg["seed"])
    image_ids = experiment.pick_subset(cfg["tuning"]["split"],
                                       cfg["tuning"]["subset_size"], cfg["seed"])
    out_dir = Path("results/validation/lambda_search")
    out_dir.mkdir(parents=True, exist_ok=True)

    lambdas = sorted(set(cfg["tuning"]["lambda_candidates"] + (args.lambdas or [])))
    results = {}
    for lam in lambdas:
        csv_path = out_dir / f"{args.method}_k{args.k}_lam{lam}.csv"
        if csv_path.exists():
            df, status = pd.read_csv(csv_path), "loaded"
        else:
            df = experiment.run_setting("val", image_ids, args.method, args.k,
                                        True, lam, cfg["seed"])
            df.to_csv(csv_path, index=False)
            status = "computed"
        results[lam] = df
        print(f"{args.method:13s} k={args.k} lambda={lam:<5} ({status})  "
              f"mIoU={df.miou.mean():.3f}  ARI={df.ari.mean():.3f}  "
              f"F={df.boundary_f.mean():.3f}  "
              f"score={experiment.selection_score(df):.3f}  "
              f"time={df.seconds.mean():.2f}s  regions={df.n_regions.mean():.2f}",
              flush=True)

    best = max(results, key=lambda lam: experiment.selection_score(results[lam]))
    print(f"selected lambda for {args.method}: {best}")
    selection = {"method": args.method, "k": args.k, "lambda": best,
                 "validation_score": experiment.selection_score(results[best])}
    with open(out_dir / f"selected_{args.method}.json", "w") as f:
        json.dump(selection, f, indent=2)


if __name__ == "__main__":
    main()
