"""Label-invariant segmentation metrics: ARI, mIoU (matched), boundary F-score."""
import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

# BSDS benchmark default: tolerance = 0.0075 * image diagonal
BOUNDARY_TOLERANCE_FRACTION = 0.0075


def contingency_matrix(reference, predicted):
    """counts[i, j] = number of pixels in reference region i and predicted region j."""
    ref_ids, ref_idx = np.unique(reference.ravel(), return_inverse=True)
    pred_ids, pred_idx = np.unique(predicted.ravel(), return_inverse=True)
    n_ref, n_pred = len(ref_ids), len(pred_ids)
    counts = np.bincount(ref_idx * n_pred + pred_idx, minlength=n_ref * n_pred)
    return counts.reshape(n_ref, n_pred)


def ari(reference, predicted):
    """Adjusted Rand Index over pixels (invariant to label IDs)."""
    return adjusted_rand_score(reference.ravel(), predicted.ravel())


def miou(reference, predicted):
    """Mean IoU after one-to-one (Hungarian) matching, averaged over reference regions."""
    intersection = contingency_matrix(reference, predicted).astype(float)
    ref_sizes = intersection.sum(axis=1, keepdims=True)
    pred_sizes = intersection.sum(axis=0, keepdims=True)
    iou = intersection / (ref_sizes + pred_sizes - intersection)
    rows, cols = linear_sum_assignment(-iou)      # maximize total IoU
    return iou[rows, cols].sum() / iou.shape[0]   # unmatched reference regions count as 0


def boundary_map(labels):
    """Boolean map: True where a pixel's label differs from its right or lower neighbor."""
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    return boundary


def boundary_f_score(reference, predicted, tolerance=None):
    """F-score of boundary pixels, allowing a small spatial tolerance (in pixels)."""
    height, width = reference.shape
    if tolerance is None:
        tolerance = BOUNDARY_TOLERANCE_FRACTION * np.hypot(height, width)
    ref_boundary = boundary_map(reference)
    pred_boundary = boundary_map(predicted)
    if not ref_boundary.any() or not pred_boundary.any():
        return 0.0
    dist_to_ref = ndimage.distance_transform_edt(~ref_boundary)
    dist_to_pred = ndimage.distance_transform_edt(~pred_boundary)
    precision = (dist_to_ref[pred_boundary] <= tolerance).mean()
    recall = (dist_to_pred[ref_boundary] <= tolerance).mean()
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def evaluate_image(predicted, annotations):
    """Score one prediction against every human annotation and average."""
    scores = {"miou": [], "ari": [], "boundary_f": []}
    for reference in annotations:
        scores["miou"].append(miou(reference, predicted))
        scores["ari"].append(ari(reference, predicted))
        scores["boundary_f"].append(boundary_f_score(reference, predicted))
    result = {name: float(np.mean(values)) for name, values in scores.items()}
    result["n_regions"] = int(len(np.unique(predicted)))
    return result
