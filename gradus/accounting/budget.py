"""# gradus.accounting.budget

Training budget implementation.
"""

__all__ = ["Budget"]

from typing                     import Any, Dict

from gradus.accounting.clock    import Clock
from gradus.accounting.progress import Progress

class Budget():
    """# Training Budget"""

    def __init__(self,
        clock:  Clock,
        limit:  int
    ):
        """# Instantiate Training Budget.

        ## Args:
            * clock (Clock):    Progress counter to limit: epochs, updates, or samples.
            * limit (int):      Maximum permitted value of the progress counter.
        """
        # If limit is not a positive integer...
        if type(limit) is not int or limit <= 0:

            # Report error.
            raise ValueError("Budget limit must be a positive integer")

        # Define properties.
        self._clock_:   Clock = Clock(clock)
        self._limit_:   int =   limit

    # PROPERTIES ===================================================================================

    @property
    def clock(self) -> Clock:
        """# Budget Progress Counter"""
        return self._clock_

    @property
    def limit(self) -> int:
        """# Maximum Permitted Progress"""
        return self._limit_

    @property
    def serial(self) -> Dict[str, Any]:
        """# Training Budget Serialization"""
        return  {
                    "clock":    self._clock_,
                    "limit":    self._limit_
                }

    # METHODS ======================================================================================

    def remaining(self,
        progress:   Progress
    ) -> int:
        """# Compute Remaining Budget.

        ## Args:
            * progress  (Progress): Current training progress.

        ## Returns:
            * int:  Remaining work in the budget's units, bounded below by zero.
        """
        # Retrieve completed work.
        completed:  int =   getattr(progress, self._clock_)

        # Provide remaining budget.
        return max(0, self._limit_ - completed)

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Training Budget Object Representation"""
        return  (
                    f"<Budget("
                    f"clock = {self._clock_}, "
                    f"limit = {self._limit_}"
                    ")>"
                )