"""# gradus.registration.entries.command_entry

Command registration entry implementation.
"""

__all__ = ["CommandEntry"]

from typing                                 import Callable, Type

from gradus.configuration                   import CommandConfig
from gradus.registration.entries.__base__   import Entry

class CommandEntry(Entry):
    """# Command Registration Entry"""

    def __init__(self,
        id:             str,
        config:         Type[CommandConfig],
        entry_point:    Callable
    ):
        """# Instantiate Command Registration Entry.

        ## Args:
            * id            (str):                  Name of command/ID of command parser.
            * config        (Type[CommandConfig]):  Command's argument configuration.
            * entry_point   (Callable):             Command's main process entry point.
        """
        # Initialize entry.
        super(CommandEntry, self).__init__(
            id =            id,
            config =        config,
            entry_point =   entry_point
        )