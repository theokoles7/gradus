"""# gradus.registration.registries.network_registry

Neural network registry system implementation.
"""

__all__ = ["NetworkRegistry"]

from typing                                     import override, TYPE_CHECKING

from gradus.registration.entries                import NetworkEntry
from gradus.registration.registries.__base__    import Registry

if TYPE_CHECKING: from gradus.networks          import NetworkT

class NetworkRegistry(Registry[NetworkEntry]):
    """# Neural Network Registration System"""

    def __init__(self):
        """# Instantiate Neural Network Registration System."""
        super(NetworkRegistry, self).__init__(id = "networks")

    # METHODS ======================================================================================

    def load_network(self,
        network_id: str,
        *args,
        **kwargs
    ) -> "NetworkT":
        """# Load & Instantiate Registered Neural Network.

        ## Args:
            * network_id    (str):  Identifier of neural network being loaded.

        ## Returns:
            * NetworkT: Network instantiated with provided arguments.
        """
        return self.get_entry(entry_id = network_id).cls(*args, **kwargs)

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> NetworkEntry:
        """# Create Neural Network Entry.

        ## Returns:
            * NetworkEntry: New neural network entry instance.
        """
        return NetworkEntry(**kwargs)