"""Loading BSDS500 images and human annotations."""
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image

DATA_ROOT = Path("data/BSR/BSDS500/data")
SPLITS = ("train", "val", "test")


def list_image_ids(split):
    """Return the sorted image IDs (file names without .jpg) of a split."""
    image_dir = DATA_ROOT / "images" / split
    return sorted(p.stem for p in image_dir.glob("*.jpg"))


def load_image(split, image_id):
    """Load one RGB image as a uint8 array of shape (H, W, 3)."""
    path = DATA_ROOT / "images" / split / f"{image_id}.jpg"
    return np.array(Image.open(path).convert("RGB"))


def load_annotations(split, image_id):
    """Load all human segmentations of one image.

    Returns a list of 2D int32 arrays (H, W); each array is one
    annotator's label map, where every pixel holds a region ID.
    """
    path = DATA_ROOT / "groundTruth" / split / f"{image_id}.mat"
    mat = sio.loadmat(path)
    annotators = mat["groundTruth"][0]
    return [ann["Segmentation"][0, 0].astype(np.int32) for ann in annotators]


def write_split_files(out_dir="configs/splits"):
    """Save the list of image IDs of every split to text files."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        ids = list_image_ids(split)
        (out_dir / f"{split}.txt").write_text("\n".join(ids) + "\n")
        print(f"{split:5s}: {len(ids)} images -> {out_dir / (split + '.txt')}")
