"""# gradus.metrics.complexity.color_variance.test.test_solid

Test case for images with no variance.
"""

from typing                                             import Dict

from torch                                              import Tensor

from gradus.metrics.complexity.color_variance.__base__  import ColorVariance

class TestSolidIsZero():
    """# Solid Color Image Tests
    
    The color variance of any solid, single-color image should simply be zero.
    """

    def test_solid_black_is_zero(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Test That Solid Black Image's Color Variance is Zero."""
        assert  ColorVariance(sample_images["solid_black"]).value == 0.0,    \
                f"Color variance of solid black image should be zero"

    def test_solid_white_is_zero(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Test That Solid White Image's Color Variance is Zero."""
        assert  ColorVariance(sample_images["solid_white"]).value == 0.0,    \
                f"Color variance of solid white image should be zero"

    def test_solid_color_is_zero(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Test That Solid Color Image's Color Variance is Zero."""
        assert  ColorVariance(sample_images["solid_red"]).value == 0.0,      \
                f"Color variance of solid color image should be zero"