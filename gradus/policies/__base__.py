"""# gradus.policies.base

Abstract data policy protocol.
"""

__all__ = ["Policy"]

from abc                import ABC, abstractmethod
from typing             import Any, Dict, FrozenSet, List

from torch.utils.data   import DataLoader, Dataset as t_Dataset

from gradus.accounting  import Budget, Progress
from gradus.telemetry   import Observation

class Policy(ABC):
    """# Abstract Data Policy"""

    def __init__(self,
        policy_id:      str,
        total_batches:  int
    ):
        """# Instantiate Data Policy.

        ## Args:
            * policy_id     (str):  Data policy identifier.
            * total_batches (int):  Total number of batches this policy orders/selects over.
        """
        from logging            import Logger

        from gradus.utilities   import get_logger

        # Define properties.
        self._id_:              str =       str(policy_id)
        self._total_batches_:   int =       int(total_batches)

        # Initialize logger.
        self.__logger__:        Logger =    get_logger(f"{self._id_}-policy")

        # Debug initialization.
        self.__logger__.debug(f"Initialized {self}")

    # PROPERTIES ===================================================================================

    @property
    def id(self) -> str:
        """# Data Policy Identifier"""
        return self._id_

    @property
    def serial(self) -> Dict[str, Any]:
        """# Data Policy Serialization"""
        return {"id": self._id_}

    @property
    def telemetry(self) -> FrozenSet[str]:
        """# Telemetry Signal(s) Required by Policy"""
        return frozenset()

    # METHODS ======================================================================================

    def step(self,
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
        # Compute decision.
        order:  List[int] = self._decide_(
                                progress =      progress,
                                budget =        budget,
                                observations =  observations
                            )

        # Assert that at least one batch is being used.
        assert  len(order) > 0, f"{self} returned empty batch order"

        # Assert that all batches are valid.
        assert  all(0 <= i < self._total_batches_ for i in order), \
                f"{self} returned out-of-range batch indices"

        # Provide batch ordering.
        return order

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
            * DataLoader:   Policy-driven train data loader.
        """
        return DataLoader(dataset = train_data, batch_sampler = self, pin_memory = True)

    # HELPERS ======================================================================================

    @abstractmethod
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
        ...

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Data Policy Object Representation"""
        return f"""<Policy(id = {self._id_})>"""