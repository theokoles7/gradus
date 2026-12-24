"""# gradus.schedules.type

Type setting/bounding for schedules.
"""

__all__ = ["ScheduleT"]

from typing                     import TypeVar

from gradus.schedules.__base__  import Schedule

# Declare schedule type.
ScheduleT = TypeVar("ScheduleT", bound = Schedule)