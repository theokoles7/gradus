"""# gradus.policies.static.base

Static, static, vanilla training set.
"""

__all__ = ["Static"]

from typing                             import List, override

from gradus.accounting                  import Budget, Progress
from gradus.policies.__base__           import Policy
from gradus.policies.static.__args__    import StaticConfig
from gradus.registration                import register_policy
from gradus.telemetry                   import Observation

@register_policy(
    id =        "static",
    config =    StaticConfig,
    tags =      ["static"]
)
class Static(Policy):
    """# Static Training Policy"""

    def __init__(self,
        total_batches:  int
    ):
        """# Instantiate Static Training Policy.

        ## Args:
            * total_batches (int):  Total number of batches this policy orders/selects over time.
        """
        # Initialize policy.
        super(Static, self).__init__(
            policy_id =     "static",
            total_batches = total_batches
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
            * observations  (List[Observation]):    Signal values observed since last step.

        ## Returns:
            * List[int]:    Ordered list of batch indices to expose.
        """
        # Always expose every batch, in its existing order.
        return list(range(self._total_batches_))