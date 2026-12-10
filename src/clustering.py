"""Pixel clustering methods and conversion of cluster labels to a label map."""
import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestCentroid

from src.preprocessing import build_features

METHODS = ("kmeans", "gmm", "agglomerative")

# Number of random pixels used to fit each method.
# Agglomerative clustering needs a much smaller sample (memory grows with n^2).
DEFAULT_SAMPLE_SIZE = {"kmeans": 20000, "gmm": 20000, "agglomerative": 4000}


def sample_pixels(features, sample_size, seed):
    """Pick a random subset of pixel rows (or all rows if sample_size is None)."""
    n_pixels = features.shape[0]
    if sample_size is None or sample_size >= n_pixels:
        return features
    rng = np.random.default_rng(seed)
    chosen = rng.choice(n_pixels, size=sample_size, replace=False)
    return features[chosen]


def _prepare(image, method, use_position, spatial_weight, sample_size, seed):
    """Build features for all pixels and a random sample to fit the model on."""
    if sample_size is None:
        sample_size = DEFAULT_SAMPLE_SIZE[method]
    features = build_features(image, use_position, spatial_weight)
    return features, sample_pixels(features, sample_size, seed)


def segment_kmeans(image, k, use_position=False, spatial_weight=0.0,
                   sample_size=None, seed=42):
    """K-means. Returns a label map of shape (H, W)."""
    height, width, _ = image.shape
    features, sample = _prepare(image, "kmeans", use_position,
                                spatial_weight, sample_size, seed)
    model = KMeans(n_clusters=k, init="k-means++", n_init=10,
                   max_iter=300, tol=1e-4, random_state=seed)
    model.fit(sample)
    return model.predict(features).reshape(height, width)


def segment_gmm(image, k, use_position=False, spatial_weight=0.0,
                sample_size=None, seed=42):
    """Gaussian mixture model with full covariances."""
    height, width, _ = image.shape
    features, sample = _prepare(image, "gmm", use_position,
                                spatial_weight, sample_size, seed)
    model = GaussianMixture(n_components=k, covariance_type="full",
                            init_params="kmeans", n_init=3, max_iter=100,
                            tol=1e-3, random_state=seed)
    model.fit(sample)
    return model.predict(features).reshape(height, width)


def segment_agglomerative(image, k, use_position=False, spatial_weight=0.0,
                          sample_size=None, seed=42):
    """Ward agglomerative clustering on a pixel sample, then nearest-centroid assignment."""
    height, width, _ = image.shape
    features, sample = _prepare(image, "agglomerative", use_position,
                                spatial_weight, sample_size, seed)
    sample_labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(sample)
    assigner = NearestCentroid().fit(sample, sample_labels)
    return assigner.predict(features).reshape(height, width)


def segment(image, method, k, use_position=False, spatial_weight=0.0,
            sample_size=None, seed=42):
    """Run one method by name ('kmeans', 'gmm' or 'agglomerative')."""
    functions = {"kmeans": segment_kmeans, "gmm": segment_gmm,
                 "agglomerative": segment_agglomerative}
    return functions[method](image, k, use_position, spatial_weight,
                             sample_size, seed)
