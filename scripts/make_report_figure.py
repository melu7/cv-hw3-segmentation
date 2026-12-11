"""Compact figure for the report: ranks 1, 100 and 200 of the test images
(highest, median, lowest average score). Same selection rule as make_figures.py."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import clustering, dataset, metrics, utils
from scripts.make_figures import CONFIGS, NAMES, config_name, paint

WANTED_RANKS = [1, 100, 200]


def main():
    params = json.load(open("configs/selected_params.json"))
    seed, k = params["seed"], params["k"]
    utils.set_global_seed(seed)
    selected = pd.read_csv("results/figures/selected_images.csv", dtype={"image_id": str})
    rows = selected[selected["rank"].isin(WANTED_RANKS)].to_dict("records")
    assert [r["rank"] for r in rows] == WANTED_RANKS, "expected ranks 1, 100 and 200"

    fig, axes = plt.subplots(len(rows), 8, figsize=(14, 2.0 * len(rows) + 0.6))
    for r, row in enumerate(rows):
        image_id = row["image_id"]
        image = dataset.load_image("test", image_id)
        annotations = dataset.load_annotations("test", image_id)
        axes[r, 0].imshow(image)
        axes[r, 0].set_ylabel(f"rank {row['rank']}\n({image_id})", fontsize=9)
        axes[r, 1].imshow(paint(image, annotations[0]))
        axes[r, 1].set_xlabel(f"{len(np.unique(annotations[0]))} regions", fontsize=9)
        for col, (method, use_pos) in enumerate(CONFIGS, start=2):
            lam = params["lambda"][method] if use_pos else 0.0
            labels = clustering.segment(image, method, k, use_position=use_pos,
                                        spatial_weight=lam, seed=seed)
            s = metrics.evaluate_image(labels, annotations)
            axes[r, col].imshow(paint(image, labels))
            axes[r, col].set_xlabel(f"{(s['miou'] + s['ari'] + s['boundary_f']) / 3:.2f}",
                                    fontsize=10)

    titles = ["Image", "Reference"]
    for method, use_pos in CONFIGS:
        titles.append(f"{NAMES[method]}\n" + ("+pos" if use_pos else "color"))
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=10)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    out = Path("results/figures")
    fig.savefig(out / "report_figure.png", dpi=300)
    print("saved results/figures/report_figure.png")


if __name__ == "__main__":
    main()
