"""# gradus.policies.pacing.base

Schedule-driven pacing policy implementation.
"""

__all__ = ["Pacing"]

from typing                             import List, override

from gradus.accounting                  import Budget, Progress
from gradus.policies.__base__           import Policy
from gradus.policies.pacing.__args__    import PacingConfig
from gradus.registration                import register_policy
from gradus.schedules                   import Schedule
from gradus.telemetry                   import Observation

@register_policy(
    id =        "pacing",
    config =    PacingConfig,
    tags =      ["monotonic"]
)
class Pacing(Policy):
    """# Pacing Policy

    Wraps a Schedule, converting its fractional pacing value into a concrete prefix of ranked
    batches.
    """

    def __init__(self,
        total_batches:  int,
        schedule_id:    str =   "linear",
        **schedule_kwargs
    ):
        """# Instantiate Pacing Policy.

        ## Args:
            * total_batches (int):  Total number of batches this policy orders/selects over.
            * schedule_id   (str):  Identifier of schedule used to compute pacing fraction. Defaults 
                                    to "linear".
        """
        from gradus.registration import SCHEDULE_REGISTRY

        # Initialize policy.
        super(Pacing, self).__init__(policy_id = "pacing", total_batches = total_batches)

        # Load wrapped schedule.
        self._schedule_:    Schedule =  SCHEDULE_REGISTRY.load_schedule(
                                            schedule_id =   schedule_id,
                                            **schedule_kwargs
                                        )

    # HELPERS ======================================================================================

    @override
    def _decide_(self,
        progress:       Progress,
        budget:         Budget,
        observations:   List[Observation]
    ) -> List[int]:
        """# Compute Batch Ordering for Current Progress.

        ## Args:
            * progress      (Progress):             Current training progress.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Observed signal values since the last step.

        ## Returns:
            * List[int]:    Ordered list of batch indices to expose.
        """
        # Compute fraction of budget elapsed.
        elapsed:    float = 1.0 - (budget.remaining(progress) / budget.limit)

        # Compute data fraction via wrapped schedule.
        fraction:   float = self._schedule_(elapsed)

        # Convert data fraction to a concrete batch count.
        count:      int =   max(1, round(fraction * self._total_batches_))

        # Expose the first `count` ranked batches.
        return list(range(count))
