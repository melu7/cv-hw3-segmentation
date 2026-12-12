"""Dataset statistics quoted in the report.

Image sizes: all three splits (images only).
Annotation statistics: train and validation only (test annotations are
reserved for the final evaluation).
"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src import dataset


def main():
    print("Image sizes (height, width) per split")
    for split in dataset.SPLITS:
        ids = dataset.list_image_ids(split)
        sizes = Counter(dataset.load_image(split, i).shape[:2] for i in ids)
        print(f"  {split:5s}: {len(ids)} images, sizes {dict(sizes)}")

    print("Annotations (train and validation only)")
    for split in ("train", "val"):
        n_annotators, n_regions = [], []
        for image_id in dataset.list_image_ids(split):
            annotations = dataset.load_annotations(split, image_id)
            n_annotators.append(len(annotations))
            n_regions += [len(np.unique(a)) for a in annotations]
        print(f"  {split:5s}: annotators per image min {min(n_annotators)}, "
              f"median {np.median(n_annotators):.0f}, max {max(n_annotators)}")
        print(f"         regions per annotation min {min(n_regions)}, "
              f"median {np.median(n_regions):.0f}, max {max(n_regions)} "
              f"({len(n_regions)} annotations)")


if __name__ == "__main__":
    main()
