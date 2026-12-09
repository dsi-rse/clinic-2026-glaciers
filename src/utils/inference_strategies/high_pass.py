"""High-pass filter enhancement for grayscale images."""

import numpy as np
from scipy.ndimage import gaussian_filter

EXPECTED_NDIM = 2


def apply_high_pass(image: np.ndarray, sigma: float = 50) -> np.ndarray:
    """Remove the slow brightness changes, so small features such as crevasses stand out.

    The result is the image minus a blurred copy of itself. The blur keeps only large-scale
    changes, so what is left is the small-scale detail.

    Args:
        image: A 2D grayscale image, without invalid values.
        sigma: Blur size in pixels. Features much smaller than this are kept. The blur reaches
            about 4 * sigma pixels, so a chunked filter needs at least that much overlap.

    Returns:
        The image minus its blurred copy, in the same units as the image.
    """
    if image.ndim != EXPECTED_NDIM:
        raise ValueError("Input image must be 2D.")

    if sigma <= 0:
        raise ValueError("Sigma must be positive.")

    return image - gaussian_filter(image, sigma)
