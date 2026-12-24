"""# gradus.metrics

Curriculum metric protocols and implementations.
"""

__all__ =   [
                # Protocol/Typing
                "Metric",
                "MetricT",

                # Complexity
                "ColorVariance",
                "CompressionRatio",
                "EdgeDensity",
                "SpatialFrequency",
                "WaveletEnergy",
                "WaveletEntropy",
            ]

from gradus.metrics.__base__    import Metric
from gradus.metrics.__type__    import MetricT

from gradus.metrics.complexity  import *