"""# gradus.schedules.base

Abstract schedule protocol.
"""

__all__ = ["Schedule"]

from abc                import ABC, abstractmethod
from logging            import Logger
from math               import isfinite
from typing             import Any, Dict

from gradus.utilities   import get_logger

class Schedule(ABC):
    """# Abstract Schedule"""

    def __init__(self,
        schedule_id:    str
    ):
        """# Instantiate Schedule.

        ## Args:
            * id    (str):  Schedule identifier.
        """
        # Define properties.
        self._id_:          str =       str(schedule_id)

        # Initialize logger.
        self.__logger__:    Logger =    get_logger(f"{self._id_}-schedule")

        # Debug initialization.
        self.__logger__.debug(f"Initialized {self}")

    # PROPERTIES ===================================================================================

    @property
    def id(self) -> str:
        """# Schedule Identifier"""
        return self._id_

    @property
    def serial(self) -> Dict[str, Any]:
        """# Schedule Serialization"""
        return  {"id": self._id_}

    # HELPERS ======================================================================================

    @abstractmethod
    def _value_(self,
        progress:   float
    ) -> float:
        """# Compute Value at Validated Progress."""
        ...

    # DUNDERS ======================================================================================

    def __call__(self,
        progress:   float
    ) -> float:
        """# Evaluate Schedule at Progress.
        
        ## Args:
            * progress  (float):    Current point in training progress, [0, 1].
        """
        # If progress value is not between 0 and 1...
        if not isfinite(progress) or not 0.0 <= progress <= 1.0:

            # Report error.
            raise ValueError("Schedule progress must be finite and within [0,1]")

        # Provide current value.
        return self._value_(progress)

    def __repr__(self) -> str:
        """# Schedule Object Representation"""
        return f"""<{self._id_.capitalize()}Schedule>"""