"""# gradus.schedules.linear.base

Linear scalar schedule implementation.
"""

__all__ = ["Linear"]

from typing                             import Any, Dict, override

from gradus.registration                import register_schedule
from gradus.schedules.__base__          import Schedule
from gradus.schedules.linear.__args__   import LinearConfig

@register_schedule(
    id =        "linear",
    config =    LinearConfig,
    tags =      ["monotonic"]
)
class Linear(Schedule):
    """# Linear Scalar Schedule"""

    def __init__(self,
        start:  float,
        stop:    float,
        **kwargs
    ):
        """# Instantiate Linear Schedule.

        ## Args:
            * start (float):    Percentage of data to begin training with.
            * stop   (float):   Percentage of data at which schedule will become static.
        """
        # Initialize schedule.
        super(Linear, self).__init__(schedule_id = "linear")

        # Define properties.
        self._start_:   float = float(start)
        self._stop_:    float = float(stop)

    # PROPERTIES ===================================================================================

    @property
    def serial(self) -> Dict[str, Any]:
        """# Linear Schedule Serialization"""
        return {"id": self._id_, "start": self._start_, "stop": self._stop_}

    # HELPERS ======================================================================================

    @override
    def _value_(self,
        progress:   float
    ) -> float:
        """# Provide Data Fraction Value for Current Progress Point.

        ## Args:
            * progress  (float):    Current training progress point.

        ## Returns:
            * float:    Data fraction for current progress point.
        """
        return self._start_ + (self._stop_ - self._start_) * progress