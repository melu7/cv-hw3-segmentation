"""Qualitative figure: image, reference, and the six method outputs for test images
selected by a fixed rule (highest / median / lowest average score)."""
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

CONFIGS = [("kmeans", False), ("kmeans", True), ("gmm", False),
           ("gmm", True), ("agglomerative", False), ("agglomerative", True)]
NAMES = {"kmeans": "k-means", "gmm": "GMM", "agglomerative": "Agglomerative"}


def config_name(method, use_position):
    return f"{method}_{'color_position' if use_position else 'color_only'}"


def paint(image, labels):
    """Paint each region with the mean RGB color of its pixels."""
    out = np.zeros_like(image)
    for region in np.unique(labels):
        mask = labels == region
        out[mask] = image[mask].mean(axis=0)
    return out


def main():
    params = json.load(open("configs/selected_params.json"))
    seed, k = params["seed"], params["k"]
    utils.set_global_seed(seed)

    # per-image combined score for every configuration, from the saved test results
    combined = {}
    for method, use_pos in CONFIGS:
        d = pd.read_csv(f"results/test/{config_name(method, use_pos)}.csv").set_index("image_id")
        combined[config_name(method, use_pos)] = (d.miou + d.ari + d.boundary_f) / 3
    combined = pd.DataFrame(combined)
    ranking = combined.mean(axis=1).sort_values(ascending=False)
    n = len(ranking)

    selection = [("highest", 0), ("highest", 1), ("median", n // 2 - 1),
                 ("median", n // 2), ("lowest", n - 2), ("lowest", n - 1)]
    rows = [{"group": g, "rank": r + 1, "image_id": str(ranking.index[r]),
             "average_score": round(float(ranking.iloc[r]), 3)} for g, r in selection]
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "selected_images.csv", index=False)

    fig, axes = plt.subplots(len(rows), 8, figsize=(17, 2.3 * len(rows)))
    max_diff = 0.0
    for row_idx, row in enumerate(rows):
        image_id = row["image_id"]
        image = dataset.load_image("test", image_id)
        annotations = dataset.load_annotations("test", image_id)
        reference = annotations[0]

        axes[row_idx, 0].imshow(image)
        axes[row_idx, 0].set_ylabel(f"{row['group']} (rank {row['rank']})\n{image_id}",
                                    fontsize=8)
        axes[row_idx, 1].imshow(paint(image, reference))
        axes[row_idx, 1].set_xlabel(f"annotator 0: {len(np.unique(reference))} regions "
                                    f"({len(annotations)} annotators)", fontsize=7)

        for col, (method, use_pos) in enumerate(CONFIGS, start=2):
            lam = params["lambda"][method] if use_pos else 0.0
            labels = clustering.segment(image, method, k, use_position=use_pos,
                                        spatial_weight=lam, seed=seed)
            scores = metrics.evaluate_image(labels, annotations)
            recomputed = (scores["miou"] + scores["ari"] + scores["boundary_f"]) / 3
            saved = combined.loc[int(image_id) if combined.index.dtype != object else image_id,
                                 config_name(method, use_pos)]
            max_diff = max(max_diff, abs(recomputed - saved))
            axes[row_idx, col].imshow(paint(image, labels))
            axes[row_idx, col].set_xlabel(f"score {recomputed:.2f}", fontsize=8)

    titles = ["Image", "Reference"]
    for method, use_pos in CONFIGS:
        lam = params["lambda"][method]
        titles.append(f"{NAMES[method]}\n" + (f"color+pos (λ={lam})" if use_pos else "color-only"))
    for col, title in enumerate(titles):
        axes[0, col].set_title(title, fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout()
    fig.savefig(out_dir / "qualitative_examples.png", dpi=200)
    fig.savefig(out_dir / "qualitative_examples.pdf")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"max |recomputed - saved| score over all panels: {max_diff:.2e}")


if __name__ == "__main__":
    main()
