"""# gradus.metrics.complexity.color_variance.test.test_type

Test case for color variance value type.
"""

from typing                                             import Dict

from torch                                              import Tensor

from gradus.metrics.complexity.color_variance.__base__  import ColorVariance

class TestValueType():
    """# Return Value Type Tests
    
    Color variance should always be a float/continuous number.
    """

    def test_return_type(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Color Variance Should Return a Float."""
        assert  isinstance(ColorVariance(sample_images["solid_black"]).value, float),    \
                f"Color variance value expected to be of type float"