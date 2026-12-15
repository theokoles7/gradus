"""# gradus.registration.entries.policy_entry

Data policy registration entry implementation.
"""

__all__ = ["PolicyEntry"]

from typing                                 import List, Optional, Type, TYPE_CHECKING

from gradus.configuration                   import PolicyConfig
from gradus.registration.entries.__base__   import Entry

if TYPE_CHECKING: from gradus.policies      import PolicyT

class PolicyEntry(Entry):
    """# Data Policy Registration Entry"""

    def __init__(self,
        id:     str,
        cls:    "PolicyT",
        config: Type[PolicyConfig],
        tags:   Optional[List[str]]
    ):
        """# Instantiate Data Policy Registration Entry.

        ## Args:
            * id        (str):                  Data policy identifier.
            * cls       (DataPolicyT):          Data policy class.
            * config    (Type[PolicyConfig]):   Data policy configuration & argument handler class.
            * tags      (List[str] | None):     Taxonomical descriptors/key words.
        """
        # Initialize entry.
        super(PolicyEntry, self).__init__(
            id =        id,
            config =    config,
            tags =      tags
        )

        # Define properties.
        self._cls_: "PolicyT" = cls

    # PROPERTIES ===================================================================================

    @property
    def cls(self) -> "PolicyT":
        """# Data Policy Class"""
        return self._cls_