"""# gradus.metrics.complexity.compression_ratio.test.test_type

Test case for compression ratio value type.
"""

from typing                                                 import Dict

from torch                                                  import Tensor

from gradus.metrics.complexity.compression_ratio.__base__   import CompressionRatio

class TestValueType():
    """# Return Value Type Tests
    
    Compression ratio should always be a float/continuous number.
    """

    def test_return_type(self,
        sample_images:   Dict[str, Tensor]
    ) -> None:
        """# Compression Ratio Should Return a Float."""
        assert  isinstance(CompressionRatio(sample_images["solid_black"]).value, float), \
                f"Compression ratio value expected to be of type float"