"""Choose k on a validation subset with color-only k-means (selection rule: highest
mean of mIoU, ARI and boundary F)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src import experiment, utils


def main():
    cfg = experiment.load_config()
    utils.set_global_seed(cfg["seed"])
    ids = experiment.pick_subset(cfg["tuning"]["split"], cfg["tuning"]["subset_size"], cfg["seed"])
    out = Path("results/validation")
    out.mkdir(parents=True, exist_ok=True)

    frames = []
    for k in cfg["tuning"]["k_candidates"]:
        df = experiment.run_setting("val", ids, "kmeans", k, False, 0.0, cfg["seed"])
        frames.append(df)
        print(f"k={k:2d}  mIoU={df.miou.mean():.3f}  ARI={df.ari.mean():.3f}  "
              f"F={df.boundary_f.mean():.3f}  score={experiment.selection_score(df):.3f}", flush=True)
    results = pd.concat(frames)
    results.to_csv(out / "k_search_kmeans_color_only.csv", index=False)
    best = max(cfg["tuning"]["k_candidates"],
               key=lambda k: experiment.selection_score(results[results.k == k]))
    print("selected k:", best)
    json.dump({"k": int(best), "criterion": "highest mean of mIoU, ARI and boundary F",
               "method_used": "kmeans color-only", "validation_images": len(ids)},
              open(out / "selected_k.json", "w"), indent=2)


if __name__ == "__main__":
    main()
