"""# gradus.telemetry

Training signal identity & observation nomenclature.
"""

__all__ =   [
                "Observation",
                "Signal",

                "sample_el2n",
                "sample_loss",
            ]

from gradus.telemetry.observation   import Observation
from gradus.telemetry.signal        import Signal

from gradus.telemetry.el2n          import sample_el2n
from gradus.telemetry.loss          import sample_loss