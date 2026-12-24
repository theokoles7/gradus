"""# gradus.accounting.clock

Training progress units.
"""

__all__ = ["Clock"]

from enum   import StrEnum

class Clock(StrEnum):
    """# Observation Signal Unit"""

    EPOCHS =    "epochs"
    SAMPLES =   "samples"
    UPDATES =   "updates"