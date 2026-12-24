"""# gradus.registration.registries.metric_registry

Metric registry system implementation.
"""

__all__ = ["MetricRegistry"]

from typing                                     import Any, Dict, List, override

from torch                                      import Tensor

from gradus.registration.entries                import MetricEntry
from gradus.registration.registries.__base__    import Registry

class MetricRegistry(Registry[MetricEntry]):
    """# Metric Registration System"""

    def __init__(self):
        """# Instantiate Metric Registration System."""
        super(MetricRegistry, self).__init__(id = "metrics")

    # METHODS ======================================================================================

    def compute(self,
        metric_id:  str,
        sample:     Tensor
    ) -> Any:
        """# Compute Registerd Metric.

        ## Args:
            * metric_id (str):      Identifier of metric being computed.
            * sample    (Tensor):   Image sample tensor whose metric is being computed.

        ## Returns:
            * Any:  Result of metric computation.
        """
        return self.get_entry(entry_id = metric_id).cls(sample).value
    
    def compute_all(self,
        sample:     Tensor,
        filter_by:  List[str] = []
    ) -> Dict[str, Any]:
        """# Compute All Registered Metrics.

        ## Args:
            * sample    (Tensor):       Image sample tensor whose metric(s) are being computed.
            * filter_by (List[str]):    Taxonomical keywords to filter which metrics are computed.

        ## Returns:
            * Dict[str, Any]:   Mapping of metric IDs to their computed values.
        """
        return  {
                    metric_id: self.get_entry(entry_id = metric_id).cls(sample).value
                    for metric_id in self.list_entries(filter_by = filter_by)
                }

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> MetricEntry:
        """# Create Metric Entry.

        ## Returns:
            * MetricEntry:  New metric entry instance.
        """
        return MetricEntry(**kwargs)