"""# gradus.registration.entries.schedule_entry

Schedule registration entry implementation.
"""

__all__ = ["ScheduleEntry"]

from typing                                 import List, Optional, Type, TYPE_CHECKING

from gradus.configuration                   import ScheduleConfig
from gradus.registration.entries.__base__   import Entry

if TYPE_CHECKING: from gradus.schedules     import ScheduleT

class ScheduleEntry(Entry):
    """# Schedule Registration Entry"""

    def __init__(self,
        id:     str,
        cls:    "ScheduleT",
        config: Type[ScheduleConfig],
        tags:   Optional[List[str]] =   None
    ):
        """# Instantiate Schedule Registration Entry.

        ## Args:
            * id        (str):                  Schedule identifier.
            * cls       (ScheduleT):            Schedule class.
            * config    (Type[ScheduleConfig]): Data schedule configuration & argument handler.
            * tags      (List[str] | None):     Taxonomical descriptors/key words.
        """
        # Initialize entry.
        super(ScheduleEntry, self).__init__(
            id =        id,
            config =    config,
            tags =      tags
        )

        # Define properties.
        self._cls_: "ScheduleT" =   cls

    # PROPERTIES ===================================================================================

    @property
    def cls(self) -> "ScheduleT":
        """# Schedule Class"""
        return self._cls_