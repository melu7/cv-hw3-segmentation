"""Color conversion and feature construction for pixel clustering."""
import numpy as np
from skimage.color import rgb2lab


def to_lab_scaled(image_rgb):
    """Convert an RGB uint8 image to Lab and scale each channel to about [0, 1].

    Returns an array of shape (H, W, 3).
    """
    lab = rgb2lab(image_rgb)                 # L in [0,100], a,b roughly [-128,127]
    lab_scaled = np.empty_like(lab)
    lab_scaled[..., 0] = lab[..., 0] / 100.0
    lab_scaled[..., 1] = (lab[..., 1] + 128.0) / 255.0
    lab_scaled[..., 2] = (lab[..., 2] + 128.0) / 255.0
    return lab_scaled


def build_features(image_rgb, use_position=False, spatial_weight=0.0):
    """Build one feature row per pixel.

    use_position=False -> [L, a, b]                       (color-only)
    use_position=True  -> [L, a, b, lam*x, lam*y]         (color and position)

    Pixels are in row-major order, so labels.reshape(H, W) restores the image.
    """
    height, width, _ = image_rgb.shape
    color = to_lab_scaled(image_rgb).reshape(-1, 3)
    if not use_position:
        return color

    scale = max(height, width)               # same scale for x and y
    ys, xs = np.mgrid[0:height, 0:width]
    x = xs.reshape(-1) / scale
    y = ys.reshape(-1) / scale
    position = spatial_weight * np.stack([x, y], axis=1)
    return np.hstack([color, position])
