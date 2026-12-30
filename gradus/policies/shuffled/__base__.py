"""# gradus.policies.shuffled.base

Shuffled, full-dataset training policy implementation.
"""

__all__ = ["Shuffled"]

from typing                             import Generator, List, override

from numpy.random                       import default_rng
from torch.utils.data                   import DataLoader, Dataset as t_Dataset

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
    """# Shuffled Policy

    Exposes the full dataset every epoch, freshly reshuffled. Never offers a curriculum ranking -
    reshuffling every epoch is incompatible with a fixed order.
    """

    def __init__(self,
        train_data:     t_Dataset,
        batch_size:     int,
        seed:           int =   1,
        **kwargs
    ):
        """# Instantiate Shuffled Policy.

        ## Args:
            * train_data    (t_Dataset):    Dataset split whose samples this policy orders.
            * batch_size    (int):          Number of samples per batch.
            * seed          (int):          Random number generation seed. Defaults to 1.
        """
        from math import ceil

        # Initialize policy.
        super(Shuffled, self).__init__(
            policy_id =     "shuffle",
            total_batches = ceil(len(train_data) / batch_size)
        )

        # Define RNG.
        self._rng_: Generator = default_rng(seed = seed)

    # METHODS ======================================================================================

    @override
    def train_loader(self,
        train_data:     t_Dataset,
        batch_size:     int,
        max_workers:    int
    ) -> DataLoader:
        """# Build Train Data Loader.

        ## Args:
            * train_data    (t_Dataset):    Dataset split to load.
            * batch_size    (int):          Number of samples per batch.
            * max_workers   (int):          Maximum number of workers allocated to data loading.

        ## Returns:
            * DataLoader:   Natively-shuffled train data loader.
        """
        return  DataLoader(
                    dataset =       train_data,
                    batch_size =    batch_size,
                    num_workers =   max_workers,
                    shuffle =       True,
                    pin_memory =    True,
                    drop_last =     False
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
            * List[int]:    Freshly shuffled list of batch indices to expose.
        """
        # Initialize array of indices.
        order:  List[int] = list(range(self._total_batches_))

        # Shuffle indices.
        self._rng_.shuffle(order)

        # Provide shuffled order.
        return order
