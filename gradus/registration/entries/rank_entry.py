"""# gradus.registration.entries.rank_entry

Rank registration entry implementation.
"""

__all__ = ["RankEntry"]

from typing                                 import List, Optional, Type, TYPE_CHECKING

from gradus.configuration                   import RankConfig
from gradus.registration.entries.__base__   import Entry

if TYPE_CHECKING: from gradus.ranks         import RankT

class RankEntry(Entry):
    """# Rank Registration Entry"""

    def __init__(self,
        id:     str,
        cls:    "RankT",
        config: Type[RankConfig],
        tags:   Optional[List[str]]
    ):
        """# Instantiate Rank Registration Entry.

        ## Args:
            * id        (str):              Rank identifier.
            * cls       (RankT):            Rank
            * config    (Type[RankConfig]): Rank configuration & argument handler class.
            * tags      (List[str] | None): Taxonomical descriptors/key words.
        """
        # Initialize entry.
        super(RankEntry, self).__init__(
            id =        id,
            config =    config,
            tags =      tags
        )

        # Define properties.
        self._cls_: "RankT" =   cls

    # PROPERTIES ===================================================================================

    @property
    def cls(self) -> "RankT":
        """# Rank Class"""
        return self._cls_