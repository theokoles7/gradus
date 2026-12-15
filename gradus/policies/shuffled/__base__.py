"""# gradus.policies.shuffled.base

Shuffled, static, vanilla training set.
"""

__all__ = ["Shuffled"]

from typing                             import Generator, List, override

from numpy.random                       import default_rng

from gradus.accounting                  import Budget, Progress
from gradus.policies.__base__           import Policy
from gradus.policies.shuffled.__args__  import ShuffledConfig
from gradus.registration                import register_policy
from gradus.telemetry                   import Observation

@register_policy(
    id =        "shuffle",
    config =    ShuffledConfig,
    tags =      ["random"]
)
class Shuffled(Policy):
    """# Shuffled Training Policy"""

    def __init__(self,
        total_batches:  int,
        seed:           int =   1
    ):
        """# Instantiate Shuffled Training Policy.

        ## Args:
            * total_batches (int):  Total number of batches this policy orders/selects over time.
        """
        # Initialize policy.
        super(Shuffled, self).__init__(
            policy_id =     "shuffle",
            total_batches = total_batches
        )

        # Define RNG.
        self._rng_: Generator = default_rng(seed = seed)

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
        # Initialize array of indices.
        order:  List[int] = list(range(self._total_batches_))

        # Shuffle indices.
        self._rng_.shuffle(order)

        # Provide shuffled order.
        return order