"""# gradus.policies.self_paced.base

Self-paced learning policy implementation.
"""

__all__ = ["SelfPaced"]

from typing                                 import Any, Dict, FrozenSet, Iterator, List, Optional, \
                                                   override

from numpy.random                           import default_rng, Generator
from torch.utils.data                       import Dataset as t_Dataset

from gradus.accounting                      import Budget, Progress
from gradus.policies.__base__               import Policy
from gradus.policies.self_paced.__args__    import SelfPacedConfig
from gradus.registration                    import register_policy
from gradus.telemetry                       import Observation

@register_policy(
    id =        "self-paced",
    config =    SelfPacedConfig,
    tags =      ["dynamic", "loss-based"]
)
class SelfPaced(Policy):
    """# Self-Paced Policy
    
    Kumar, Packer & Koller (NeurIPS 2010). Trains on the full dataset for `warmup_epochs` epochs,
    then alternates: include every sample whose most recent loss falls under a threshold, train one
    epoch on only those, grow the threshold by `mu`, repeat. No ranking/metric support - difficulty
    comes entirely from the model's own loss, not an external heuristic.
    """

    def __init__(self,
        train_data:     t_Dataset,
        batch_size:     int,
        seed:           int =       1,
        warmup_epochs:  int =       2,
        mu:             float =     1.3,
        **kwargs
    ):
        """# Instantiate Self-Paced Policy.

        ## Args:
            * train_data    (t_Dataset):    Dataset split whose samples this policy selects over.
            * batch_size    (int):          Number of samples per batch.
            * seed          (int):          Random number generation seed. Defaults to 1.
            * warmup_epochs (int):          Epochs of full-dataset training before restriction
                                            begins (T0 in the paper). Defaults to 2.
            * mu            (float):        Threshold growth factor applied each epoch after
                                            warm-up. Defaults to 1.3.
        """
        # Define properties.
        self._batch_size_:      int =               int(batch_size)
        self._total_samples_:   int =               len(train_data)
        self._warmup_epochs_:   int =               int(warmup_epochs)
        self._mu_:              float =             float(mu)
        self._lambda_:          Optional[float] =   None
        self._rng_:             Generator =         default_rng(seed = int(seed))

        # Start fully-included, for warm-up.
        self._active_:          List[List[int]] =   self._chunk_(list(range(self._total_samples_)))

        # Initialize policy.
        super(SelfPaced, self).__init__(
            policy_id =     "self-paced",
            total_batches = self._total_samples_
        )

    # PROPERTIES ===================================================================================

    @property
    def serial(self) -> Dict[str, Any]:
        """# Self-Paced Policy Serialization"""
        return  {
            "id":               self._id_,
            "warmup_epochs":    self._warmup_epochs_,
            "mu":               self._mu_
        }

    @property
    def telemetry(self) -> FrozenSet[str]:
        """# Telemetry Signal(s) Required by Policy"""
        return frozenset({"loss"})

    # METHODS ======================================================================================

    def set_order(self,
        order:  List[int]
    ) -> None:
        """# Set Active Sample Selection.

        ## Args:
            * order (List[int]):    Sample indices selected for inclusion.
        """
        # Clamp to valid range.
        valid_order:    List[int] = [i for i in order if 0 <= i < self._total_samples_]

        # Always expose at least one sample.
        if not valid_order: valid_order = [0]

        # Shuffle before chunking - inclusion is decided by loss, not presentation order.
        self._rng_.shuffle(valid_order)

        # Apply selection.
        self._active_:  List[List[int]] = self._chunk_(valid_order)

    @override
    def step(self,
        progress:       Progress,
        budget:         Budget,
        observations:   List[Observation]
    ) -> List[int]:
        """# Compute Sample Selection for Current Progress.

        Overrides the base implementation. `_decide_` here returns sample indices, not batch
        indices, so validation bounds against total sample count instead of total batch count.

        ## Args:
            * progress      (Progress):             Current training progress.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Signal values observed since last step.

        ## Returns:
            * List[int]:    Selected sample indices.
        """
        # Compute decision.
        order:  List[int] = self._decide_(
                                progress =      progress,
                                budget =        budget,
                                observations =  observations
                            )

        # Assert that at least one sample is being used.
        assert  len(order) > 0, f"{self} returned empty sample selection"

        # Assert that all samples are valid.
        assert  all(0 <= i < self._total_samples_ for i in order), \
                f"{self} returned out-of-range sample indices"

        # Provide sample selection.
        return order

    # HELPERS ======================================================================================

    def _chunk_(self,
        indices:    List[int]
    ) -> List[List[int]]:
        """# Chunk Sample Indices into Batches.

        ## Args:
            * indices   (List[int]):    Sample indices to chunk.

        ## Returns:
            * List[List[int]]:  Indices chunked into `batch_size`-sized batches.
        """
        return  [
                    indices[i : i + self._batch_size_]
                    for i in range(0, len(indices), self._batch_size_)
                ]

    @override
    def _decide_(self,
        progress:       Progress,
        budget:         Budget,
        observations:   List[Observation]
    ) -> List[int]:
        """# Compute Sample Selection for Current Progress.

        ## Args:
            * progress      (Progress):             Current training progress.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Signal values observed since last step.

        ## Returns:
            * List[int]:    Selected sample indices.
        """
        # During warm-up, train on everything.
        if progress.epochs < self._warmup_epochs_: return list(range(self._total_samples_))

        # Retrieve per-sample losses observed this epoch.
        losses: List[float] = next(o.value for o in observations if o.signal.id == "loss")

        # On the first post-warmup epoch, set the threshold just above the median loss - guarantees
        # more than half the samples are selected, per the paper's initialization criterion.
        if self._lambda_ is None:   self._lambda_: float = sorted(losses)[len(losses) // 2]

        # Otherwise, grow the threshold.
        else:                       self._lambda_: float = self._lambda_ * self._mu_

        # Select every sample whose loss falls under the threshold.
        return [i for i, loss in enumerate(losses) if loss <= self._lambda_]

    # DUNDERS ======================================================================================

    def __iter__(self) -> Iterator[List[int]]:
        """# Yield from Active Batches."""
        yield from self._active_

    def __len__(self) -> int:
        """# Active Batch Quantity"""
        return len(self._active_)