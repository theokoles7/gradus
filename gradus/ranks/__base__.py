"""# gradus.ranks.base

Abstract curriculum rank protocol.
"""

__all__ = ["Rank"]

from abc        import ABC, abstractmethod
from functools  import cached_property
from typing     import List

from pandas     import DataFrame

class Rank(ABC):
    """# Abstract Curriculum Rank"""

    def __init__(self,
        rank_id:    str,
        dataset_id: str,
        metric:     str,
        scores:     DataFrame,
        seed:       int =   1
    ):
        """# Instantiate Curriculum Rank.

        ## Args:
            * rank_id       (str):          Rank identifier.
            * dataset_id    (str):          Identifier of dataset whose samples are being ranked.
            * metric        (str):          Metric by which samples are being ranked.
            * scores        (DataFrame):    Dataset metric scores.
            * seed          (int):          Random number generation seed. Defaults to 1.
        """
        from logging            import Logger

        from gradus.utilities   import get_logger

        # Define properties.
        self._id_:          str =       str(rank_id)
        self._dataset_id_:  str =       str(dataset_id)
        self._metric_:      str =       str(metric)
        self._scores_:      DataFrame = scores
        self._seed_:        int =       int(seed)

        # Initialize logger.
        self.__logger__:    Logger =    get_logger(f"{self._id_}-rank")

        # Debug initialization.
        self.__logger__.debug(f"Initialized {self}")

    # PROPERTIES ===================================================================================

    @property
    def id(self) -> str:
        """# Rank Identifier"""
        return self._id_

    @cached_property
    def indices(self) -> List[int]:
        """# Ranked Sample Indices"""
        return self._rank_()

    # HELPERS ======================================================================================

    @abstractmethod
    def _rank_(self) -> List[int]:
        """# Compute Ranked Indices.

        ## Returns:
            * List[int]:    Ranked sample indices.
        """
        ...

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Rank Object Representation"""
        return f"""<Rank(id = {self._id_})>"""