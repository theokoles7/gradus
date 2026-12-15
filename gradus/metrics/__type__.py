"""# gradus.metrics.type

Type setting/bounding for curriculum metric.
"""

__all__ = ["MetricT"]

from typing                     import TypeVar

from gradus.metrics.__base__    import Metric

# Declare metric type.
MetricT = TypeVar("MetricT", bound = Metric)