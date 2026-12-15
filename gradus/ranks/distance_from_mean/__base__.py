"""# gradus.ranks.distance_from_mean.base

Distance from mean rank implementation.
"""

__all__ = ["DistanceFromMean"]

from typing                                     import List, override

from pandas                                     import DataFrame

from gradus.ranks.__base__                      import Rank
from gradus.ranks.distance_from_mean.__args__   import DistanceFromMeanConfig
from gradus.registration                        import register_rank

@register_rank(
    id =        "distance-from-mean",
    config =    DistanceFromMeanConfig,
    tags =      ["distance-based"]
)
class DistanceFromMean(Rank):
    """# Distance From Mean Rank"""

    def __init__(self,
        dataset_id: str,
        metric:     str,
        scores:     DataFrame,
        seed:       int =   1
    ):
        """# Instantiate Distance From Mean Curriculum Rank.

        ## Args:
            * dataset_id    (str):          Identifier of dataset whose samples are being ranked.
            * metric        (str):          Metric by which samples are being ranked.
            * scores        (DataFrame):    Dataset metric scores.
            * seed          (int):          Random number generation seed. Defaults to 1.
        """
        # Initialize rank.
        super(DistanceFromMean, self).__init__(
            rank_id =       "distance-from-mean",
            dataset_id =    dataset_id,
            metric =        metric,
            scores =        scores,
            seed =          seed
        )

    # HELPERS ======================================================================================

    @override
    def _rank_(self) -> List[int]:
        """# Sort Indices in Order of Distance from Mean According to Specified Metric.

        ## Returns:
            * List[int]:    Ranked indices.
        """
        # Compute mean metric value.
        mean:   float = self._scores_[self._metric_].mean()

        # Provide indices in order of absolute distance from the mean.
        return  self._scores_.assign(distance = (self._scores_[self._metric_] - mean).abs())    \
                .sort_values("distance")["index"].tolist()