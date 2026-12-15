"""# gradus.registration.registries.schedule_registry

Schedule registry system implementation.
"""

__all__ = ["ScheduleRegistry"]

from typing                                     import override, TYPE_CHECKING

from gradus.registration.entries                import ScheduleEntry
from gradus.registration.registries.__base__    import Registry

if TYPE_CHECKING: from gradus.schedules         import ScheduleT

class ScheduleRegistry(Registry[ScheduleEntry]):
    """# Schedule Registration System"""

    def __init__(self):
        """# Instantiate Schedule Registration System."""
        super(ScheduleRegistry, self).__init__(id = "schedules")

    # METHODS ======================================================================================

    def load_schedule(self,
        schedule_id:    str,
        *args,
        **kwargs
    ) -> "ScheduleT":
        """# Load & Instantiate Registered Schedule.

        ## Args:
            * schedule_id   (str):  Identifier of schedule being loaded.

        ## Returns:
            * ScheduleT:    Schedule instantiated with provided arguments.
        """
        return self.get_entry(entry_id = schedule_id).cls(*args, **kwargs)

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> ScheduleEntry:
        """# Create Schedule Entry.

        ## Returns:
            * ScheduleEntry:    New schedule entry instance.
        """
        return ScheduleEntry(**kwargs)