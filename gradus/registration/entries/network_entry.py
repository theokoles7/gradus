"""# gradus.registration.entries.network_entry

Neural network registration entry implementation.
"""

__all__ = ["NetworkEntry"]

from typing                                 import List, Optional, Type, TYPE_CHECKING

from gradus.configuration                   import NetworkConfig
from gradus.registration.entries.__base__   import Entry

if TYPE_CHECKING: from gradus.networks      import NetworkT

class NetworkEntry(Entry):
    """# Neural Network Registration Entry"""

    def __init__(self,
        id:     str,
        cls:    "NetworkT",
        config: Type[NetworkConfig],
        tags:   Optional[List[str]]
    ):
        """# Instantiate Neural Network Registration Entry.

        ## Args:
            * id        (str):                  Neural network identifier.
            * cls       (NetworkT):             Neural network class.
            * config    (Type[NetworkConfig]):  Neural network configuration & argument handler 
                                                class.
            * tags      (List[str] | None):     Taxonomical descriptors/key words.
        """
        # Initialize entry.
        super(NetworkEntry, self).__init__(
            id =        id,
            config =    config,
            tags =      tags
        )

        # Define properties.
        self._cls_: "NetworkT" =    cls

    # PROPERTIES ===================================================================================

    @property
    def cls(self) -> "NetworkT":
        """# Neural Network Class"""
        return self._cls_