"""# gradus.curricula.base

Curriculum implementation.
"""

__all__ = ["Curriculum"]

from functools              import cached_property
from pathlib                import Path
from typing                 import List, Optional

from torch.utils.data       import BatchSampler, DataLoader, Dataset as t_Dataset, SequentialSampler

from gradus.accounting      import Budget, Progress
from gradus.artifacts       import DatasetMetrics
from gradus.curricula.scope import Scope
from gradus.policies        import Policy
from gradus.registration    import POLICY_REGISTRY
from gradus.telemetry       import Observation

class Curriculum(BatchSampler):
    """# Curriculum
    
    DataLoader-facing integration that orders a dataset's samples/batches by a metric-driven rank.
    """

    def __init__(self,
        dataset_id:     str,
        train_data:     t_Dataset,
        metric_id:      str,
        rank_id:        str,
        scope:          Scope =             Scope.SAMPLE_WISE,
        policy_id:      Optional[str] =     None,
        batch_size:     int =               128,
        seed:           int =               1,
        **kwargs
    ):
        """# Instantiate Curriculum.

        ## Args:
            * dataset_id    (str):          Identifier of dataset whose samples will be ordered.
            * train_data    (t_Dataset):    Dataset split whose samples will be ordered.
            * metric_id     (str):          Metric by which samples will be ranked.
            * rank_id       (str):          Ranking scheme being applied to metric scores.
            * scope         (Scope):        Scope over which ranking is applied. Defaults to 
                                            Scope.SAMPLE_WISE.
            * policy_id     (str | None):   Identifier of dynamic curriculum policy.
            * batch_size    (int):          Number of samples per batch. Defaults to 128.
            * seed          (int):          Random number generation seed. Defaults to 1.
        """
        # Define properties.
        self._dataset_id_:  str =               dataset_id
        self._train_data_:  t_Dataset =         train_data
        self._metric_id_:   str =               str(metric_id)
        self._rank_id_:     str =               str(rank_id)
        self._scope_:       Scope =             scope
        self._policy_id_:   Optional[str] =     policy_id
        self._batch_size_:  int =               int(batch_size)
        self._seed_:        int =               int(seed)

        # Initialize batch sampler.
        super(Curriculum, self).__init__(
            sampler =       SequentialSampler(self._train_data_),
            batch_size =    self._batch_size_,
            drop_last =     False
        )

        # Set current set of batches as active.
        self._active_:      List[List[int]] =   self.batches

    # PROPERTIES ===================================================================================

    @cached_property
    def batches(self) -> List[List[int]]:
        """# Batches Constructed According to Curriculum"""
        return  (
                    self._sample_wise_rank_() if self._scope_ == \
                    Scope.SAMPLE_WISE else self._batch_wise_rank_()
                )

    @cached_property
    def policy(self) -> Optional[Policy]:
        """# Curriculum Policy"""
        # If no policy is defined, return nothing.
        if self._policy_id_ is None: return None

        # Otherwise, load policy from registry.
        return  POLICY_REGISTRY.load_policy(
                    policy_id =     self._policy_id_,
                    total_batches = len(self.batches)
                )

    @cached_property
    def scores(self) -> DatasetMetrics:
        """# Dataset Metrics & Scores used in Curriculum"""
        return  DatasetMetrics(
                    dataset_id =    self._dataset_id_,
                    num_samples =   len(self._train_data_),
                    metric_id =     self._metric_id_,
                    seed =          self._seed_,
                    scores_path =   Path("./.cache/scores/")
                )

    @property
    def train_loader(self) -> DataLoader:
        """# Train Split Data Loader"""
        return  DataLoader(
                    dataset =       self._train_data_,
                    batch_sampler = self,
                    pin_memory =    True
                )

    # METHODS ======================================================================================

    def set_order(self,
        order:  List[int]
    ) -> None:  
        """# Set Active Batch Ordering.

        ## Args:
            * order (List[int]):    Ordered list of batch indices to expose. Values outside of the 
                                    valid range are dropped. 
        """
        # Clamp to valid range.
        total:          int =       len(self.batches)
        valid_order:    List[int] = [i for i in order if 0 <= i < total]

        # Always expose at least one batch.
        if not valid_order: valid_order = [0]

        # Apply ordering.
        self._active_:  List[int] = [self.batches[i] for i in valid_order]

    def step(self,
        progress:       Progress,
        budget:         Budget,
        observations:   List[Observation]
    ) -> None:
        """# Advance Policy & Apply Updated Batch Ordering.

        ## Args:
            * progress      (Progress):             Current training progress.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Signal values observed since last step.

        ## Returns:
            * List[int]:    Next ordered list of batch indices to expose.
        """
        # If there is no policy in effect, this is a no-op.
        if self.policy is None: return

        # Otherwise, advance policy.
        self.set_order(self.policy.step(progress, budget, observations))

    # HELPERS ======================================================================================

    def _batch_wise_rank_(self) -> List[List[int]]:
        """# Construct Batch-Wise Ranked Batches.

        Shuffles indices before chunking, then ranks samples within each chunk independently.

        ## Returns:
            * List[List[int]]:  Batch-wise ranked indices.
        """
        from numpy.random           import default_rng
        from gradus.registration    import RANK_REGISTRY

        # Gather indices.
        indices:    List[int] = list(range(len(self.scores.scores)))

        # Shuffle indices before chunking.
        default_rng(seed = self._seed_).shuffle(indices)

        # Rank within each shuffled chunk.
        return  [
                    RANK_REGISTRY.sort_indices(
                        rank_id =       self._rank_id_,
                        dataset_id =    self._dataset_id_,
                        metric =        self._metric_id_,
                        scores =        self.scores.scores.iloc[indices[i:i + self._batch_size_]],
                        seed =          self._seed_
                    )
                    for i in range(0, len(indices), self._batch_size_)
                ]

    def _sample_wise_rank_(self) -> List[List[int]]:
        """# Construct Sample-Wise Ranked Batches.

        Ranks all samples globally, then chunks sequentially.

        ## Returns:
            * List[List[int]]:  Sample-wise ranked indices.
        """
        from gradus.registration import RANK_REGISTRY

        # Rank all samples globally.
        indices:    List[int] = RANK_REGISTRY.sort_indices(
                                    rank_id =     self._rank_id_,
                                    dataset_id =  self._dataset_id_,
                                    metric =      self._metric_id_,
                                    scores =      self.scores.scores,
                                    seed =        self._seed_
                                )

        # Chunk sequentially.
        return [indices[i:i + self._batch_size_] for i in range(0, len(indices), self._batch_size_)]

    # DUNDERS ======================================================================================

    def __iter__(self):
        """# Yield Active Batches."""
        yield from self._active_

    def __len__(self) -> int:
        """# Active Batch Quantity"""
        return len(self._active_)