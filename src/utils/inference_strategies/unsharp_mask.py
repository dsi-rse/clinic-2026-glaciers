"""Unsharp masking enhancement for grayscale images."""

import numpy as np
from skimage.filters import unsharp_mask

EXPECTED_NDIM = 2


def apply_unsharp_mask(
    image: np.ndarray,
    radius: float = 1.0,
    amount: float = 1.0,
) -> np.ndarray:
    """Sharpen image details using unsharp masking.

    The image is blurred with a Gaussian filter, and the difference between the image and the
    blurred copy (the fine detail) is added back, scaled by amount.

    Args:
        image: 2D grayscale image, without NaN values.
        radius: Size of the Gaussian blur in pixels; must be positive. Larger values sharpen
            coarser features.
        amount: How much of the detail is added back; zero or more. 0 leaves the image
            unchanged and larger values sharpen more.

    Returns:
        The sharpened image, with the same shape and the same units as the input.

    Raises:
        ValueError: If the image is not 2D, radius is not positive or amount is negative.
    """
    if image.ndim != EXPECTED_NDIM:
        raise ValueError("Input image must be 2D.")

    if radius <= 0:
        raise ValueError("Radius must be positive.")

    if amount < 0:
        raise ValueError("Amount cannot be negative.")

    return unsharp_mask(
        image,
        radius=radius,
        amount=amount,
        preserve_range=True,
    )
