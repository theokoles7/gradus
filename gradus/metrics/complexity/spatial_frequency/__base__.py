"""# gradus.metrics.complexity.spatial_frequency.base

Measurement of sample's root mean squared of row/column pixel differences.
"""

__all__ = ["SpatialFrequency"]

from functools                                              import cached_property
from typing                                                 import override, Union

from torch                                                  import device as t_device, Tensor

from gradus.metrics.__base__                                import Metric
from gradus.metrics.complexity.spatial_frequency.__args__   import SpatialFrequencyConfig
from gradus.registration                                    import register_metric
from gradus.utilities                                       import determine_device

@register_metric(
    id =        "spatial-frequency",
    config =    SpatialFrequencyConfig,
    tags =      ["complexity", "data-centric"]
)
class SpatialFrequency(Metric):
    """# Spatial Frequency Metric
    
    ***Spatial frequency*** is a measure of how often sinusoidal components (as determined by the 
    Fourier   transform) of the structure repeat per unit of distance.

    ## NOTES:

    * Low Spatial Frequency:    Corresponds to large, broad, and slow changing-features acros an 
                                image (such as gradual background gradients, large shapes, or   \
                                overall lighting).
    * High Spatial Frequency:   Corresponds to fine details, sharp edges, noise, and rapid 
                                transitions over short distances (such as hairs, text, or brick \
                                textures).
    * Fourier Transform:        An image can be mathematically converted from the normal spatial 
                                domain *(x,y)* into the frequency domain *(u,v)*, where it is   \
                                broken down into a sum of sinusoidal wave components with       \
                                varying frequencies, directions, and phases.
    * Unit of Measurement:      Often expressed in cycles per meter, cycles per degree of visual 
                                angle (in human vision studies), or line pairs per millimeter   \
                                in optical systems and photography.
    """

    def __init__(self,
        sample: Tensor, *,
        device: Union[str, t_device] =  "auto"
    ):
        """# Calculate Sample's Spatial Frequency.

        ## Args:
            * sample    (Tensor):       Sample whose spatial frequency is being calculated.
            * device    (str | device): Torch computation device. Defaults to "auto".
        """
        # Initialize metric.
        super(SpatialFrequency, self).__init__(metric_id = "spatial-frequency")
        
        # Define properties.
        self._device_:  t_device =  determine_device(device)
        self._sample_:  Tensor =    sample.to(self._device_)

    # PROPERTIES ===================================================================================

    @cached_property
    def column_frequency(self) -> float:
        """# RMS of Vertical Differences"""
        # Calculate vertical difference.
        col_diff:   Tensor =    self.image[:, 1:] - self.image[:, :-1]

        # Calculate root mean squared of difference.
        return (col_diff ** 2).mean().item() ** 0.5

    @cached_property
    def frequency(self) -> float:
        """# Total Spatial Frequency of Image"""
        from math   import sqrt

        return sqrt(self.row_frequency ** 2 + self.column_frequency ** 2)

    @cached_property
    def image(self) -> Tensor:
        """# Sample Normalized for Float Precision"""
        # Copy sample.
        image:  Tensor =    self._sample_

        # If sample is 3D, average to one dimension.
        if image.dim() == 3: image = image.mean(dim = 0)

        # Convert to float for precision.
        return image.float()

    @cached_property
    def row_frequency(self) -> float:
        """# RMS of Horizontal Differences"""
        # Calculate horizontal difference.
        row_diff:   Tensor =    self.image[1:,:] - self.image[:-1,:]

        # Calculate root mean squared of difference.
        return (row_diff ** 2).mean().item() ** 0.5

    @override
    @cached_property
    def value(self) -> float:
        """# Total Spatial Frequency of Image"""
        return self.frequency