"""# gradus.metrics.complexity.color_variance.test.test_grayscale

Test case for grayscale image inputs.
"""

from typing                                             import Dict

from torch                                              import Tensor

from gradus.metrics.complexity.color_variance.__base__  import ColorVariance

class TestGrayscale():
    """# Grayscale Image Tests"""

    def test_grayscale_returns_float(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Test That Grayscale Image Color Variance is a Float."""
        # Take the mean of a solid black image (will be zero).
        gray:   Tensor =    sample_images["solid_black"].mean(dim = 0)

        # Ensure that the color variance of a 1-channel image is still a float.
        assert  isinstance(ColorVariance(gray).value, float),   \
                f"Color variance of a 1-channel image should still be a float."

    def test_grayscale_solid_is_zero(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Grayscale Solid Image Should Have Zero Variance."""
        # Take the mean of a solid black image (will be zero).
        gray = sample_images["solid_black"].mean(dim = 0)

        # Ensure that the color variance of a solid, 1-channel image is zero.
        assert  ColorVariance(gray).value == 0.0,   \
                f"Color variance of a solid, 1-channel image should be zero."