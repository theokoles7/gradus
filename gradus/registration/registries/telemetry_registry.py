"""# gradus.registration.registries.telemetry_registry

Sample-wise telemetry registry system implementation.
"""

__all__ = ["TelemetryRegistry"]

from typing                                     import Dict, FrozenSet, List, override, \
                                                       TYPE_CHECKING

from torch                                      import device as t_device
from torch.utils.data                           import Dataset as t_Dataset

from gradus.registration.entries                import TelemetryEntry
from gradus.registration.registries.__base__    import Registry

if TYPE_CHECKING: from gradus.networks          import Network

class TelemetryRegistry(Registry[TelemetryEntry]):
    """# Sample-Wise Telemetry Registration System"""

    def __init__(self):
        """# Instantiate Telemetry Registration System."""
        super(TelemetryRegistry, self).__init__(id = "telemetry")

    # METHODS ======================================================================================

    def compute(self,
        signal_ids: FrozenSet[str],
        network:    "Network",
        train_data: t_Dataset,
        batch_size: int,
        device:     t_device
    ) -> Dict[str, List[float]]:
        """# Compute Requested Sample-Wise Telemetry Signals.

        ## Args:
            * signal_ids    (FrozenSet[str]):   Identifiers of telemetry signals to compute.
            * network       (Network):          Network to evaluate samples against.
            * train_data    (t_Dataset):        Dataset split whose samples are being scored.
            * batch_size    (int):              Number of samples per evaluation batch.
            * device        (t_device):         Chosen computation device.

        ## Returns:
            * Dict[str, List[float]]:   Map of signal ID to sample-wise scores.
        """
        return  {
                    signal_id:  self.dispatch(
                                    entry_id =      signal_id,
                                    network =       network,
                                    train_data =    train_data,
                                    batch_size =    batch_size,
                                    device =        device
                                )
                    for signal_id in signal_ids
                }

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> TelemetryEntry:
        """# Create Telemetry Entry.

        ## Returns:
            * TelemetryEntry:   New telemetry entry instance.
        """
        return TelemetryEntry(**kwargs)