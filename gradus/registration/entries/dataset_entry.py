"""# gradus.registration.entries.dataset_entry

Dataset registration entry implementation.
"""

__all__ = ["DatasetEntry"]

from typing                                 import List, Optional, Type, TYPE_CHECKING

from gradus.configuration                   import DatasetConfig
from gradus.registration.entries.__base__   import Entry

if TYPE_CHECKING:

    from gradus.datasets                    import DatasetT

class DatasetEntry(Entry):
    """# Dataset Registration Entry"""

    def __init__(self,
        id:             str,
        cls:            "DatasetT",
        config:         Type[DatasetConfig],
        tags:           Optional[List[str]]
    ):
        """# Instantiate Dataset Registration Entry.

        ## Args:
            * id        (str):                  Dataset identifier.
            * cls       (DatasetT):             Dataset class.
            * config    (Type[DatasetConfig]):  Dataset configuration & argument handler class.
            * tags      (List[str] | None):     Taxonomical descriptors/key words.
        """
        # Initialize entry.
        super(DatasetEntry, self).__init__(
            id =        id,
            config =    config,
            tags =      tags
        )

        # Define properties.
        self._cls_: "DatasetT" =   cls

    # PROPERTIES ===================================================================================

    @property
    def cls(self) -> "DatasetT":
        """# Dataset Class"""
        return self._cls_
