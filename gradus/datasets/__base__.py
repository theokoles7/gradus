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
from gradus.policies    import Policy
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
        max_workers:    int =           0,
        seed:           int =           1,
        policy_id:      str =           "static",
        metric_id:      Optional[str] = None,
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
            * max_workers   (int):          Maximum number of workers allocated to data
                                            preprocessing. Defaults to max system core count.
            * seed          (int):          Random number generation seed. Defaults to 1.
            * policy_id     (str):          Policy governing how training data is exposed. Defaults
                                            to "static".
            * metric_id     (str | None):   Metric by which samples will be ranked, enabling
                                            curriculum learning. Only used by policies that support
                                            it. Defaults to None (no curriculum).
            * **kwargs:                     Remaining policy-specific keyword arguments, forwarded
                                            to whichever policy is active.
        """
        # Define properties.
        self._id_:            str =           str(dataset_id)
        self._train_data_:    t_Dataset =     train_data
        self._test_data_:     t_Dataset =     test_data
        self._batch_size_:    int =           int(batch_size)
        self._epochs_:        int =           int(epochs)
        self._max_workers_:   int =           int(max_workers)
        self._seed_:          int =           int(seed)
        self._policy_id_:     str =           str(policy_id)
        self._metric_id_:     Optional[str] = metric_id
        self._policy_kwargs_: Dict[str, Any] = kwargs

        # Initialize logger.
        self.__logger__:      Logger =        get_logger(f"{self._id_}-dataset")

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

    @cached_property
    def policy(self) -> Policy:
        """# Dataset Training Policy"""
        from gradus.registration import POLICY_REGISTRY

        return  POLICY_REGISTRY.load_policy(
                    policy_id =     self._policy_id_,
                    dataset_id =    self._id_,
                    train_data =    self._train_data_,
                    batch_size =    self._batch_size_,
                    seed =          self._seed_,
                    metric_id =     self._metric_id_,
                    **self._policy_kwargs_
                )

    @property
    def requires_sample_losses(self) -> bool:
        """# Whether Active Policy Requires Per-Sample Loss Telemetry"""
        # If policy is trivial, simply False.
        if self._is_trivial_policy_(): return False

        # Otherwise, allow policy to indicate.
        return self.policy.requires_sample_losses

    @property
    def serial(self) -> Dict[str, Any]:
        """# Dataset Serialization"""
        return {"id": self._id_, "policy": self.policy.serial}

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
        # Trivial policies reuse the plain, DataLoader-native shuffling path - no reason to
        # reimplement per-epoch reshuffling ourselves when RandomSampler already does it correctly.
        if self._is_trivial_policy_():
            return  DataLoader(
                        dataset =       self._train_data_,
                        batch_size =    self._batch_size_,
                        num_workers =   self._max_workers_,
                        shuffle =       self._policy_id_ == "shuffle",
                        pin_memory =    True,
                        drop_last =     False
                    )

        # Otherwise, let the active policy govern batch order.
        return  DataLoader(
                    dataset =       self._train_data_,
                    batch_sampler = self.policy,
                    pin_memory =    True
                )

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
        """# Advance Active Policy.

        ## Args:
            * progress      (Progress):             Current training progress snapshot.
            * budget        (Budget):               Budget against which progress is interpreted.
            * observations  (List[Observation]):    Signal values observed since the last step.
        """
        # Trivial policies never need stepping.
        if self._is_trivial_policy_(): return

        # Advance policy, then apply its updated batch ordering.
        order: List[int] = self.policy.step(progress = progress, budget = budget, observations = observations)
        self.policy.set_order(order)

    # HELPERS ======================================================================================

    def _is_trivial_policy_(self) -> bool:
        """# Active Policy is Trivial?

        Trivial policies (shuffling, or static with no curriculum) require no dynamic batch
        ordering, and are served directly by the plain DataLoader instead.

        ## Returns:
            * bool: True, if the active policy requires no dynamic batch ordering.
        """
        return self._policy_id_ == "shuffle" or (self._policy_id_ == "static" and self._metric_id_ is None)

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Dataset Object Representation"""
        return  (
                    f"""<{self._id_.upper()}Dataset({self.num_classes} classes, """
                    f"""{self.size} samples, batch-size = {self._batch_size_})>"""
                )
