"""# gradus.registration.registries.command_registry

Command registry system implementation.
"""

__all__ = ["CommandRegistry"]

from typing                                     import override

from gradus.registration.registries.__base__    import Registry
from gradus.registration.entries                import CommandEntry

class CommandRegistry(Registry[CommandEntry]):
    """# Command Registration System"""

    def __init__(self):
        """# Instantiate Command Registration System."""
        super(CommandRegistry, self).__init__(id = "commands")

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> CommandEntry:
        """# Create Command Entry.

        ## Returns:
            * CommandEntry: New command entry instance.
        """
        return CommandEntry(**kwargs)