"""# gradus.ranks.descending.base

Descending rank implementation.
"""

__all__ = ["Descending"]

from typing                             import List, override

from pandas                             import DataFrame

from gradus.ranks.__base__              import Rank
from gradus.ranks.descending.__args__   import DescendingConfig
from gradus.registration                import register_rank

@register_rank(
    id =        "descending",
    config =    DescendingConfig,
    tags =      ["monotonic"]
)
class Descending(Rank):
    """# Descending Rank"""

    def __init__(self,
        dataset_id: str,
        metric:     str,
        scores:     DataFrame,
        seed:       int =   1
    ):
        """# Instantiate Descending Curriculum Rank.

        ## Args:
            * dataset_id    (str):          Identifier of dataset whose samples are being ranked.
            * metric        (str):          Metric by which samples are being ranked.
            * scores        (DataFrame):    Dataset metric scores.
            * seed          (int):          Random number generation seed. Defaults to 1.
        """
        # Initialize rank.
        super(Descending, self).__init__(
            rank_id =       "descending",
            dataset_id =    dataset_id,
            metric =        metric,
            scores =        scores,
            seed =          seed
        )

    # HELPERS ======================================================================================

    @override
    def _rank_(self) -> List[int]:
        """# Sort Indices in Descending Order According to Specified Metric.

        ## Returns:
            * List[int]:    Ranked indices.
        """
        return self._scores_.sort_values(by = self._metric_, ascending = False)["index"].tolist()