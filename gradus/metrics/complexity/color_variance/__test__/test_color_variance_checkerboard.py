"""# gradus.metrics.complexity.color_variance.test.test_checkerboard

Test case for checkerboard images.
"""

from typing                                             import Dict

from torch                                              import Tensor

from gradus.metrics.complexity.color_variance.__base__  import ColorVariance

class TestCheckerboardIsPositive():
    """# CheckerBoard Image Tests
    
    The color variance of any checkerboard image should be greater than zero.
    """

    def test_checkerboard_is_positive(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Checkerboard Image Should Have Positive Variance."""
        assert  ColorVariance(sample_images["checker_bw_2x2"]).value > 0.0,  \
                f"Color variance of checker image is no longer positive"