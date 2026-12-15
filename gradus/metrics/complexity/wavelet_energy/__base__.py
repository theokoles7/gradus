"""# gradus.metrics.complexity.wavelet_energy.base

Measurement of wavelet energy of an image.
"""

__all__ = ["WaveletEnergy"]

from functools                                          import cached_property
from typing                                             import List, override

from numpy.typing                                       import NDArray
from torch                                              import Tensor

from gradus.metrics.__base__                            import Metric
from gradus.metrics.complexity.wavelet_energy.__args__  import WaveletEnergyConfig
from gradus.registration                                import register_metric

@register_metric(
    id =        "wavelet-energy",
    config =    WaveletEnergyConfig,
    tags =      ["complexity", "data-centric", "wavelet-decomposition"]
)
class WaveletEnergy(Metric):
    """# Wavelet Energy Metric"""

    def __init__(self,
        sample:     Tensor, *,

        wavelet:    str =   "db2",
        level:      int =   None
    ):
        """# Calculate Sample's Wavelet Energy.

        ## Args:
            * sample    (Tensor):   Sample whose wavelet energy is being measured.
            * wavelet   (str):      Wavelet family to use. Defaults to "db2".
            * level     (int):      Decomposition level. Defaults to None.
        """
        # Initialize metric.
        super(WaveletEnergy, self).__init__(metric_id = "wavelet-energy")

        # Define properties.
        self._sample_:  Tensor =    sample
        self._wavelet_: str =       str(wavelet)
        self._level_:   int =       level

    # PROPERTIES ===================================================================================

    @cached_property
    def coefficients(self) -> NDArray:
        """# Wavelet Decomposition Coefficients"""
        from pywt   import wavedec2

        return wavedec2(self.image, wavelet = self._wavelet_, level = self._level_)

    @cached_property
    def image(self) -> NDArray:
        """# Sample Normalized to NDArray"""
        # Copy sample.
        image:  Tensor =    self._sample_

        # If sample is 3D, average to one dimension.
        if image.dim() == 3: image = image.mean(dim = 0)

        # Convert to NDArray.
        return image.detach().cpu().numpy()

    @cached_property
    def level_energies(self) -> List[float]:
        """# Level-Wise Wavelet Energies"""
        from numpy  import sum as np_sum

        return  [
                    sum(float(np_sum(d ** 2)) for d in detail_coeffs)
                    for detail_coeffs in self.coefficients[1:]
                ]

    @cached_property
    def total_energy(self) -> float:
        """# Sample's Total Wavelet Energy"""
        # Sum energies.
        energy: float = sum(self.level_energies)

        # Provide total energy.
        return 0.0 if energy < 1e-6 else energy

    @override
    @cached_property
    def value(self) -> float:
        """# Sample's Total Wavelet Energy"""
        return self.total_energy