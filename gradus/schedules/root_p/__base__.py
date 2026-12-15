"""# gradus.schedules.root_p.base

Root-p competence pacing schedule implementation.
"""

__all__ = ["RootP"]

from typing                             import override

from gradus.registration                import register_schedule
from gradus.schedules.__base__          import Schedule
from gradus.schedules.root_p.__args__   import RootPConfig

@register_schedule(
    id =        "root-p",
    config =    RootPConfig,
    tags =      ["monotonic", "competence"]
)
class RootP(Schedule):
    """# Root-P Competence Pacing Schedule"""

    def __init__(self,
        c0: float = 0.01,
        p:  float = 2.0
    ):
        """# Instantiate Root-P Competence Pacing Schedule.

        ## Args:
            * c0    (float, optional):  Initial competence (fraction of data to begin training 
                                        with). Defaults to 0.01.
            * p     (float, optional):  Root exponent controlling growth curve shape. p = 2 
                                        (square-root) is the value used in the original papers. 
                                        Defaults to 2.0.
        """
        # Initialize schedule.
        super(RootP, self).__init__(schedule_id = "root-p")

        # Define properties.
        self._c0_:  float = float(c0)
        self._p_:   float = float(p)

    # HELPERS ======================================================================================

    @override
    def _value_(self,
        progress:   float
    ) -> float:
        """# Provide Competence Value for Current Progress Point.

        ## Args:
            * progress  (float):    Current training progress point.

        ## Returns:
            * float:    Competence (data fraction) for current progress point.
        """
        return  min(1.0, (progress * (1.0 - self._c0_ ** self._p_) + \
                self._c0_ ** self._p_) ** (1.0 / self._p_))