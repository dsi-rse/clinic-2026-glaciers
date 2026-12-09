"""Contrast Limited Adaptive Histogram Equalization (CLAHE) for grayscale images."""

import numpy as np
from skimage.exposure._adapthist import NR_OF_GRAY, _clahe

EXPECTED_NDIM = 2


def apply_clahe(
    image: np.ndarray,
    low: float,
    high: float,
    kernel_size: int = 256,
    clip_limit: float = 0.01,
) -> np.ndarray:
    """Boost local contrast, so faint features get brighter against their surroundings.

    The image is scaled to 0..1 between low and high, equalized, and scaled back to the
    original units. A fixed low and high (instead of the minimum and maximum of each image)
    keeps the result the same when a large frame is filtered in chunks. This calls the core
    of skimage's equalize_adapthist directly, because that function stretches its input and
    output by each image's own minimum and maximum.

    Args:
        image: A 2D grayscale image, without invalid values.
        low: Value that becomes 0 (values below it are clipped).
        high: Value that becomes 1 (values above it are clipped).
        kernel_size: Side in pixels of the regions equalized one by one. A chunked filter needs
            at least this much overlap, and chunk borders on a multiple of it.
        clip_limit: Higher values give more contrast (skimage default is 0.01).

    Returns:
        The equalized image, in the same units as the image (between low and high).
    """
    if image.ndim != EXPECTED_NDIM:
        raise ValueError("Input image must be 2D.")

    if high <= low:
        raise ValueError("High must be larger than low.")

    if kernel_size < 1:
        raise ValueError("Kernel size must be positive.")

    scaled = np.clip((image - low) / (high - low), 0, 1)
    levels = np.round(scaled * (NR_OF_GRAY - 1)).astype(np.min_scalar_type(NR_OF_GRAY))
    equalized = _clahe(levels, [kernel_size, kernel_size], clip_limit, 256) / (
        NR_OF_GRAY - 1
    )
    return low + equalized * (high - low)
