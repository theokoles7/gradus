"""# gradus.policies.static.base

Static, full-dataset training policy implementation.
"""

__all__ = ["Static"]

from typing                             import Any, Dict, List, Optional, override

from torch.utils.data                   import DataLoader, Dataset as t_Dataset

from gradus.accounting                  import Budget, Progress
from gradus.curricula.scope             import Scope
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
    """# Static Policy

    Exposes the full dataset every epoch, unchanged - no reshuffling, and optionally a static
    (non-progressive) curriculum ranking.
    """

    def __init__(self,
        dataset_id:     str,
        train_data:     t_Dataset,
        batch_size:     int,
        seed:           int =               1,
        metric_id:      Optional[str] =     None,
        rank_id:        str =               "ascending",
        scope:          Scope =             Scope.SAMPLE_WISE,
        **kwargs
    ):
        """# Instantiate Static Policy.

        ## Args:
            * dataset_id    (str):          Identifier of dataset whose samples this policy orders.
            * train_data    (t_Dataset):    Dataset split whose samples this policy orders.
            * batch_size    (int):          Number of samples per batch.
            * seed          (int):          Random number generation seed. Defaults to 1.
            * metric_id     (str | None):   Metric by which samples will be ranked, enabling a
                                            static curriculum. Defaults to None (natural order).
            * rank_id       (str):          Ranking scheme applied to metric scores. Only used if
                                            metric_id is specified. Defaults to "ascending".
            * scope         (Scope):        Scope over which ranking is applied. Only used if
                                            metric_id is specified. Defaults to Scope.SAMPLE_WISE.
        """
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
        super(Static, self).__init__(policy_id = "static", total_batches = total_batches)

    # PROPERTIES ===================================================================================

    @property
    def serial(self) -> Dict[str, Any]:
        """# Static Policy Serialization"""
        # If no curriculum is in effect, only the policy id is relevant.
        if self._curriculum_ is None: return {"id": self._id_}

        # Otherwise, include the curriculum's own configuration.
        return {"id": self._id_, **self._curriculum_.serial}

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
            * DataLoader:   Natively-ordered train data loader, if no curriculum is in effect;
                            otherwise the policy-driven loader.
        """
        # If a curriculum is in effect, let it drive batch composition.
        if self._curriculum_ is not None: return    super(Static, self).train_loader(
                                                        train_data =    train_data,
                                                        batch_size =    batch_size,
                                                        max_workers =   max_workers
                                                    )

        # Otherwise, natural (unshuffled) order via the plain DataLoader.
        return  DataLoader(
                    dataset =       train_data,
                    batch_size =    batch_size,
                    num_workers =   max_workers,
                    shuffle =       False,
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
            * List[int]:    Ordered list of batch indices to expose.
        """
        # Always expose every batch, in its existing (natural or ranked) order.
        return list(range(self._total_batches_))

    # DUNDERS ======================================================================================

    def __iter__(self):
        """# Yield Active Batches."""
        if self._curriculum_ is not None: yield from self._curriculum_
        else: yield from self._active_

    def __len__(self) -> int:
        """# Active Batch Quantity"""
        return self._total_batches_
