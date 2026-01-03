from skimage.feature import local_binary_pattern
from skimage.color import rgb2gray
import numpy as np


def extract_upper_face(img_rgb):
    h = img_rgb.shape[0]
    return img_rgb[: h // 2, :, :]


def lbp_features(img_rgb, P=8, R=1):
    """Compute LBP histogram on input RGB image.

    To avoid skimage warnings about floating point images, cast to uint8.
    Return a normalized float32 histogram.
    """
    # ensure uint8 input for stable LBP behavior
    if img_rgb.dtype != np.uint8:
        # scale floats in [0,1] or clip large ranges
        img = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8) if np.issubdtype(img_rgb.dtype, np.floating) else img_rgb.astype(np.uint8)
    else:
        img = img_rgb

    gray = rgb2gray(img)
    lbp = local_binary_pattern(gray, P, R, method='uniform')
    bins = int(P + 2)
    hist, _ = np.histogram(lbp.ravel(), bins=bins, range=(0, bins))
    hist = hist.astype('float32')
    hist /= (hist.sum() + 1e-6)
    return hist
