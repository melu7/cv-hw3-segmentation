"""Pixel clustering methods and conversion of cluster labels to a label map."""
import numpy as np
from sklearn.cluster import KMeans

from src.preprocessing import build_features


def sample_pixels(features, sample_size, seed):
    """Pick a random subset of pixel rows (or all rows if sample_size is None)."""
    n_pixels = features.shape[0]
    if sample_size is None or sample_size >= n_pixels:
        return features
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_pixels, size=sample_size, replace=False)
    return features[chosen]


def segment_kmeans(image, k, use_position=False, spatial_weight=0.0,
                   sample_size=20000, seed=42):
    """Segment an RGB image with k-means. Returns a label map of shape (H, W)."""
    height, width, _ = image.shape
    features = build_features(image, use_position, spatial_weight)
    sample = sample_pixels(features, sample_size, seed)

    model = KMeans(n_clusters=k, init="k-means++", n_init=10,
                   max_iter=300, tol=1e-4, random_state=seed)
    model.fit(sample)                         # learn centroids from the sample
    labels = model.predict(features)          # assign ALL pixels to a centroid
    return labels.reshape(height, width)
