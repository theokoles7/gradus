"""# gradus.metrics.complexity.edge_density.base

Measurement of image's density using Canny edge detection.
"""

__all__ = ["EdgeDensity"]

from functools                                          import cached_property
from typing                                             import override

from numpy.typing                                       import NDArray
from torch                                              import Tensor

from gradus.metrics.__base__                            import Metric
from gradus.metrics.complexity.edge_density.__args__    import EdgeDensityConfig
from gradus.registration                                import register_metric

@register_metric(
    id =        "edge-density",
    config =    EdgeDensityConfig,
    tags =      ["complexity", "data-centric"]
)
class EdgeDensity(Metric):
    """# Edge Density Metric"""

    def __init__(self,
        sample: Tensor, *,

        low:    int =   100,
        high:   int =   200
    ):
        """# Calculate Sample's Edge Density.

        ## Args:
            * sample    (Tensor):   Sample whose edge density is being calculated.
            * low       (int):      Canny low threshold. Defaults to 100.
            * high      (int):      Canny high threshold. Defaults to 200.
        """
        # Initialize metric.
        super(EdgeDensity, self).__init__(metric_id = "edge-density")
        
        # Define properties.
        self._sample_:  Tensor =    sample
        self._low_:     int =       int(low)
        self._high_:    int =       int(high)

    # PROPERTIES ===================================================================================

    @cached_property
    def density(self) -> float:
        """# Sample's Edge Density"""
        return self.edge_count / self.total_pixels

    @cached_property
    def edge_count(self) -> int:
        """# Number of Edges Detected in Image"""
        from numpy  import count_nonzero

        return int(count_nonzero(self.edges))

    @cached_property
    def edges(self) -> NDArray:
        """# Image Edge Detection"""
        from cv2    import Canny

        return Canny(self.normalized_image, self._low_, self._high_)

    @cached_property
    def normalized_image(self) -> NDArray:
        """# Sample Normalized to NDArray"""
        from cv2    import COLOR_RGB2GRAY, cvtColor
        from numpy  import uint8

        # Convert sample (Tensor) to NDArray.
        image:  NDArray =   self._sample_.detach().cpu().numpy()

        # If 2D image...
        if image.ndim == 3:

            # If single channel...
            if image.shape[0] == 1:

                # Squeeze channel dimension.
                image = image.squeeze(0)

            # Otherwise, transpose 3-channel.
            else: image = cvtColor(image.transpose(1, 2, 0), COLOR_RGB2GRAY)

        # Scale to [0, 255].
        if image.max() <= 1.0: image = (image * 255)

        # Convert values to uint8.
        return image.astype(uint8)

    @cached_property
    def total_pixels(self) -> int:
        """# Total Number of Pixels in Image"""
        return self.edges.size

    @override
    @cached_property
    def value(self) -> float:
        """# Sample's Edge Density"""
        return self.density