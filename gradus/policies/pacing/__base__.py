"""# gradus.policies.pacing.base

Schedule-driven pacing policy implementation.
"""

__all__ = ["Pacing"]

from typing                            import Any, Dict, List, Optional, override

from torch.utils.data                  import Dataset as t_Dataset

from gradus.accounting                 import Budget, Progress
from gradus.curricula.scope            import Scope
from gradus.policies.__base__          import Policy
from gradus.policies.pacing.__args__   import PacingConfig
from gradus.registration               import register_policy
from gradus.schedules                  import Schedule
from gradus.telemetry                  import Observation

@register_policy(
    id =        "pacing",
    config =    PacingConfig,
    tags =      ["monotonic"]
)
class Pacing(Policy):
    """# Pacing Policy

    Wraps a Schedule, converting its fractional pacing value into a concrete, growing prefix of
    batches - ranked, if a metric was specified, or in natural order otherwise.
    """

    def __init__(self,
        dataset_id:     str,
        train_data:     t_Dataset,
        batch_size:     int,
        seed:           int =               1,
        metric_id:      Optional[str] =     None,
        rank_id:        str =               "ascending",
        scope:          Scope =             Scope.SAMPLE_WISE,
        schedule_id:    str =               "linear",
        **schedule_kwargs
    ):
        """# Instantiate Pacing Policy.

        ## Args:
            * dataset_id    (str):          Identifier of dataset whose samples this policy orders.
            * train_data    (t_Dataset):    Dataset split whose samples this policy orders.
            * batch_size    (int):          Number of samples per batch.
            * seed          (int):          Random number generation seed. Defaults to 1.
            * metric_id     (str | None):   Metric by which samples will be ranked. Defaults to
                                            None (paces over natural order).
            * rank_id       (str):          Ranking scheme applied to metric scores. Only used if
                                            metric_id is specified. Defaults to "ascending".
            * scope         (Scope):        Scope over which ranking is applied. Only used if
                                            metric_id is specified. Defaults to Scope.SAMPLE_WISE.
            * schedule_id   (str):          Identifier of schedule used to compute pacing fraction.
                                            Defaults to "linear".
            * **schedule_kwargs:            Schedule-specific keyword arguments.
        """
        from gradus.registration import SCHEDULE_REGISTRY

        # Define properties.
        self._batch_size_:  int =                   int(batch_size)

        # Build curriculum, if a metric was specified; otherwise chunk the natural order.
        self._curriculum_:  Optional["Curriculum"] = None
        if metric_id:

            from gradus.curricula import Curriculum

            self._curriculum_ = Curriculum(
                dataset_id =    dataset_id,
                train_data =    train_data,
                metric_id =     metric_id,
                rank_id =       rank_id,
                scope =         scope,
                batch_size =    self._batch_size_,
                seed =          seed
            )

        else:
            total_samples:   int =             len(train_data)
            self._batches_:  List[List[int]] = [
                                                    list(range(i, min(i + self._batch_size_, total_samples)))
                                                    for i in range(0, total_samples, self._batch_size_)
                                                ]
            self._active_:   List[List[int]] = self._batches_

        # Compute total batch quantity.
        total_batches:   int = (
            len(self._curriculum_) if self._curriculum_ is not None else len(self._batches_)
        )

        # Initialize policy.
        super(Pacing, self).__init__(policy_id = "pacing", total_batches = total_batches)

        # Load wrapped schedule.
        self._schedule_:    Schedule =  SCHEDULE_REGISTRY.load_schedule(
                                            schedule_id =   schedule_id,
                                            **schedule_kwargs
                                        )

    # PROPERTIES ===================================================================================

    @property
    def serial(self) -> Dict[str, Any]:
        """# Pacing Policy Serialization"""
        # Always include the wrapped schedule's own configuration.
        base: Dict[str, Any] = {"id": self._id_, "schedule": self._schedule_.serial}

        # If no curriculum is in effect, that's the complete picture.
        if self._curriculum_ is None: return base

        # Otherwise, include the curriculum's own configuration too.
        return {**base, **self._curriculum_.serial}

    # METHODS ======================================================================================

    def set_order(self,
        order:  List[int]
    ) -> None:
        """# Set Active Batch Ordering.

        ## Args:
            * order (List[int]):    Ordered list of batch indices to expose.
        """
        # If a curriculum is in effect, delegate to it.
        if self._curriculum_ is not None:
            self._curriculum_.set_order(order)
            return

        # Clamp to valid range.
        total:          int =       len(self._batches_)
        valid_order:    List[int] = [i for i in order if 0 <= i < total]

        # Always expose at least one batch.
        if not valid_order: valid_order = [0]

        # Apply ordering.
        self._active_:  List[List[int]] = [self._batches_[i] for i in valid_order]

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

        # Expose the first `count` batches.
        return list(range(count))

    # DUNDERS ======================================================================================

    def __iter__(self):
        """# Yield Active Batches."""
        if self._curriculum_ is not None: yield from self._curriculum_
        else: yield from self._active_

    def __len__(self) -> int:
        """# Active Batch Quantity"""
        return self._total_batches_
