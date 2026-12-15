"""# gradus.datasets.base

Abstract dataset protocol.
"""

__all__ = ["Dataset"]

from abc                import ABC
from functools          import cached_property
from logging            import Logger
from typing             import Any, Dict, List, Optional, Tuple

from torch.utils.data   import DataLoader, Dataset as t_Dataset

from gradus.accounting  import Budget, Progress
from gradus.curricula   import Curriculum, Scope
from gradus.telemetry   import Observation
from gradus.utilities   import get_logger

class Dataset(ABC):
    """# Abstract Dataset"""

    def __init__(self,
        dataset_id:     str,
        train_data:     t_Dataset,
        test_data:      t_Dataset,
        epochs:         int,
        batch_size:     int =           128,
        shuffle:        bool =          False,
        max_workers:    int =           0,
        metric_id:      Optional[str] = None,
        rank_id:        str =           "ascending",
        scope:          Scope =         Scope.SAMPLE_WISE,
        policy_id:      Optional[str] = None,
        seed:           int =           1,
        **kwargs
    ):
        """# Instantiate Dataset.

        ## Args:
            * dataset_id    (str):          Dataset identifier/name.
            * train_data    (t_Dataset):    Dataset's training split.
            * test_data     (t_Dataset):    Dataset's testing split.
            * epochs        (int):          Number of epochs for which training will be conducted.
                                            Defaults to 128.
            * batch_size    (int):          Number of samples to include in each training batch.
            * shuffle       (bool):         Shuffle training samples on each epoch. Ignored if
                                            metric_id is specified. Defaults to False.
            * max_workers   (int):          Maximum number of workers allocated to data
                                            preprocessing. Defaults to max system core count.
            * metric_id     (str | None):   Metric by which samples will be ranked, enabling
                                            curriculum learning. Defaults to None (no curriculum).
            * rank_id       (str):          Ranking scheme applied to metric scores. Only used if
                                            metric_id is specified. Defaults to "ascending".
            * scope         (Scope):        Scope over which curriculum ranking is applied. Only
                                            used if metric_id is specified. Defaults to
                                            Scope.SAMPLE_WISE.
            * policy_id     (str | None):   Data policy governing curriculum progression. Only
                                            used if metric_id is specified. Defaults to None.
            * seed          (int):          Random number generation seed. Defaults to 1.

        ## Raises:
            * ValueError:   If shuffle is True while metric_id is also specified, or if policy_id
                            is specified without metric_id.
        """
        # If shuffle & curriculum both requested, their orderings conflict.
        if shuffle and metric_id is not None:
            raise ValueError(
                "`shuffle` cannot be used alongside `metric_id` - curriculum ordering already "
                "supersedes it"
            )

        # If a policy is given with no metric, there is no curriculum for it to govern.
        if policy_id is not None and metric_id is None:
            raise ValueError(
                "`policy_id` requires `metric_id` to be specified - there is no curriculum to "
                "govern"
            )

        # Define properties.
        self._id_:          str =           str(dataset_id)
        self._train_data_:  t_Dataset =     train_data
        self._test_data_:   t_Dataset =     test_data
        self._batch_size_:  int =           int(batch_size)
        self._epochs_:      int =           int(epochs)
        self._max_workers_: int =           int(max_workers)
        self._seed_:        int =           int(seed)
        self._shuffle_:     bool =          bool(shuffle)
        self._metric_id_:   Optional[str] = metric_id
        self._rank_id_:     Optional[str] = rank_id
        self._scope_:       Scope =         Scope(scope)
        self._policy_id_:   Optional[str] = policy_id

        # Initialize logger.
        self.__logger__:    Logger =    get_logger(f"{self._id_}-dataset")

        # Debug initialization.
        self.__logger__.debug(f"Initialized {self}")

    # PROPERTIES ===================================================================================

    @property
    def batch_size(self) -> int:
        """# Training Batch Size"""
        return self._batch_size_

    @cached_property
    def channels(self) -> int:
        """# Input Channel Count"""
        return self.input_shape[0]

    @cached_property
    def classes(self) -> List[str]:
        """# Classification Classes"""
        return self._train_data_.classes

    @cached_property
    def curriculum(self) -> Optional["Curriculum"]:
        """# Dataset Curriculum"""
        # If rank or metric are undefined, no curriculum can be constructed.
        if self._metric_id_ is None or self._rank_id_ is None: return None

        # Otherwise, build curriculum.
        return  Curriculum(
                    dataset_id =    self._id_,
                    train_data =    self._train_data_,
                    metric_id =     self._metric_id_,
                    rank_id =       self._rank_id_,
                    scope =         self._scope_,
                    policy_id =     self._policy_id_,
                    batch_size =    self._batch_size_,
                    seed =          self._seed_,
                )

    @cached_property
    def height(self) -> int:
        """# Input Height"""
        return self.input_shape[1]

    @property
    def id(self) -> str:
        """# Dataset Identifier"""
        return self._id_

    @cached_property
    def input_shape(self) -> Tuple[int, int, int]:
        """# Expected Input Shape (C, H, W)"""
        return tuple(self._train_data_[0][0].shape)

    @cached_property
    def num_classes(self) -> int:
        """# Number of Classification Classes"""
        return len(self.classes)

    @property
    def serial(self) -> Dict[str, Any]:
        """# Dataset Serialization"""
        return  {
                    "id":           self._id_,
                    "shuffled":     self._shuffle_,
                    "metric_id":    self._metric_id_,
                    "rank_id":      self._rank_id_,
                    "scope":        self._scope_,
                    "policy_id":    self._policy_id_,
                }

    @property
    def shuffled(self) -> bool:
        """# Shuffled Every Epoch"""
        return self._shuffle_

    @cached_property
    def size(self) -> int:
        """# Total Sample Quantity"""
        return len(self._train_data_) + len(self._test_data_)

    @property
    def test_data(self) -> t_Dataset:
        """# Testing Split Data"""
        return self._test_data_

    @cached_property
    def test_loader(self) -> DataLoader:
        """# Test Split Data Loader"""
        return  DataLoader(
                    dataset =       self._test_data_,
                    batch_size =    self._batch_size_,
                    num_workers =   self._max_workers_,
                    pin_memory =    True,
                    shuffle =       False,
                    drop_last =     False
                )

    @property
    def train_data(self) -> t_Dataset:
        """# Taining Split Data"""
        return self._train_data_

    @cached_property
    def train_loader(self) -> DataLoader:
        """# Train Split Data Loader"""
        # If no curriculum is defined...
        if self.curriculum is None:

            # Use standard data loader.
            return  DataLoader(
                        dataset =       self._train_data_,
                        batch_size =    self._batch_size_,
                        num_workers =   self._max_workers_,
                        shuffle =       self._shuffle_,
                        pin_memory =    True,
                        drop_last =     False
                    )

        # Otherwise, allow curriculum to govern batch order.
        return self.curriculum.train_loader

    @cached_property
    def width(self) -> int:
        """# Input Width"""
        return self.input_shape[2]

    # METHODS ======================================================================================

    def step(self,
        progress:       Progress,
        budget:         Budget,
        observations:   List[Observation]
    ) -> None:
        """# Advance Curriculum Policy.

        ## Args:
            * progress      (Progress):             Current training progress snapshot.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Signal values observed since the last step.
        """
        # If no curriculum is defined, there is nothing to advance.
        if self.curriculum is None: return

        # Otherwise, update curriculum based on progress.
        self.curriculum.step(progress = progress, budget = budget, observations = observations)
    
    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Dataset Object Representation"""
        return  (
                    f"""<{self._id_.upper()}Dataset({self.num_classes} classes, """
                    f"""{self.size} samples, batch-size = {self._batch_size_})>"""
                )