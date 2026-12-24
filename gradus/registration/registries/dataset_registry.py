"""# gradus.registration.registries.dataset_registry

Dataset registry system implementation.
"""

__all__ = ["DatasetRegistry"]

from typing                                      import override, TYPE_CHECKING

from gradus.registration.registries.__base__     import Registry
from gradus.registration.entries                 import DatasetEntry

if TYPE_CHECKING:

    from gradus.datasets                         import DatasetT

class DatasetRegistry(Registry[DatasetEntry]):
    """# Dataset Registration System"""

    def __init__(self):
        """# Instantiate Dataset Registration System."""
        super(DatasetRegistry, self).__init__(id = "datasets")

    # METHODS ======================================================================================

    def load_dataset(self,
        dataset_id: str,
        *args,
        **kwargs
    ) -> "DatasetT":
        """# Load & Instantiate Registered Dataset.

        ## Args:
            * dataset_id    (str):  Identifier of dataset being loaded.

        ## Returns:
            * DatasetT: Dataset instantiated with provided arguments.
        """
        return self.get_entry(entry_id = dataset_id).cls(*args, **kwargs)

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> DatasetEntry:
        """# Create Dataset Entry.

        ## Returns:
            * DatasetEntry: New dataset entry instance.
        """
        return DatasetEntry(**kwargs)
