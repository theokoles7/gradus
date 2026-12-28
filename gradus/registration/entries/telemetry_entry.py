"""# gradus.registration.entries.telemetry_entry

Telemetry registration entry implementation.
"""

__all__ = ["TelemetryEntry"]

from typing                                 import Callable

from gradus.registration.entries.__base__   import Entry

class TelemetryEntry(Entry):
    """# Telemetry Registration Entry"""

    def __init__(self,
        id:             str,
        entry_point:    Callable
    ):
        """# Instantiate Telemetry Registration Entry.

        ## Args:
            * id            (str):      Telemetry signal identifier.
            * entry_point   (Callable): Sample-wise telemetry computation function.
        """
        # Initialize entry.
        super(TelemetryEntry, self).__init__(
            id =            id,
            entry_point =   entry_point
        )