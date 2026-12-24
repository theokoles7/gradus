"""# gradus.schedules

Pacing & pruning data-control schedules.
"""

__all__ =   [
                # Protocol/Typing
                "Schedule",
                "ScheduleT",

                # Concrete
                "Linear",
                "RootP",
            ]

from gradus.schedules.__base__  import Schedule
from gradus.schedules.__type__  import ScheduleT

from gradus.schedules.linear    import Linear
from gradus.schedules.root_p    import RootP