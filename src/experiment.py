"""Run segmentation methods on a split and collect per-image scores."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src import clustering, dataset, metrics


def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def pick_subset(split, subset_size, seed):
    """Fixed random subset of image IDs (sorted, reproducible from the seed)."""
    ids = dataset.list_image_ids(split)
    if subset_size is None or subset_size >= len(ids):
        return ids
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(ids), size=subset_size, replace=False)
    return [ids[i] for i in sorted(chosen)]


def run_setting(split, image_ids, method, k, use_position, spatial_weight,
                seed, allow_test=False):
    """Segment every image with one setting; return one row of scores per image."""
    if split == "test" and not allow_test:
        raise ValueError("Refusing to run on the test split. "
                         "Test is for the final evaluation only.")
    rows = []
    for image_id in image_ids:
        image = dataset.load_image(split, image_id)
        annotations = dataset.load_annotations(split, image_id)

        start = time.perf_counter()
        labels = clustering.segment(image, method, k, use_position,
                                    spatial_weight, seed=seed)
        seconds = time.perf_counter() - start    # segmentation time only

        scores = metrics.evaluate_image(labels, annotations)
        scores.update({"image_id": image_id, "method": method, "k": k,
                       "use_position": use_position,
                       "spatial_weight": spatial_weight if use_position else 0.0,
                       "seconds": seconds})
        rows.append(scores)
    return pd.DataFrame(rows)


def selection_score(df):
    """Average of mean mIoU, mean ARI and mean boundary F over the images."""
    return float(np.mean([df["miou"].mean(), df["ari"].mean(), df["boundary_f"].mean()]))
