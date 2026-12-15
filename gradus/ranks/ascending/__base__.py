"""# gradus.ranks.ascending.base

Ascending rank implementation.
"""

__all__ = ["Ascending"]

from typing                             import List, override

from pandas                             import DataFrame

from gradus.ranks.__base__              import Rank
from gradus.ranks.ascending.__args__    import AscendingConfig
from gradus.registration                import register_rank

@register_rank(
    id =        "ascending",
    config =    AscendingConfig,
    tags =      ["monotonic"]
)
class Ascending(Rank):
    """# Ascending Rank"""

    def __init__(self,
        dataset_id: str,
        metric:     str,
        scores:     DataFrame,
        seed:       int =   1
    ):
        """# Instantiate Ascending Curriculum Rank.

        ## Args:
            * dataset_id    (str):          Identifier of dataset whose samples are being ranked.
            * metric        (str):          Metric by which samples are being ranked.
            * scores        (DataFrame):    Dataset metric scores.
            * seed          (int):          Random number generation seed. Defaults to 1.
        """
        # Initialize rank.
        super(Ascending, self).__init__(
            rank_id =       "ascending",
            dataset_id =    dataset_id,
            metric =        metric,
            scores =        scores,
            seed =          seed
        )

    # HELPERS ======================================================================================

    @override
    def _rank_(self) -> List[int]:
        """# Sort Indices in Ascending Order According to Specified Metric.

        ## Returns:
            * List[int]:    Ranked indices.
        """
        return self._scores_.sort_values(by = self._metric_)["index"].tolist()