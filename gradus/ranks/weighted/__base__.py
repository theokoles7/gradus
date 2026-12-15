"""# gradus.ranks.weighted.base

Weighted rank implementation.
"""

__all__ = ["Weighted"]

from typing                         import List, override

from pandas                         import DataFrame

from gradus.ranks.__base__          import Rank
from gradus.ranks.weighted.__args__ import WeightedConfig
from gradus.registration            import register_rank

@register_rank(
    id =        "weighted",
    config =    WeightedConfig,
    tags =      ["correlation"]
)
class Weighted(Rank):
    """# Weighted Rank"""

    def __init__(self,
        dataset_id: str,
        metric:     str,
        scores:     DataFrame,
        seed:       int =   1
    ):
        """# Instantiate Weighted Curriculum Rank.

        ## Args:
            * dataset_id    (str):          Identifier of dataset whose samples are being ranked.
            * metric        (str):          Metric by which samples are being ranked.
            * scores        (DataFrame):    Dataset metric scores.
            * seed          (int):          Random number generation seed. Defaults to 1.
        """
        # Initialize rank.
        super(Weighted, self).__init__(
            rank_id =       "weighted",
            dataset_id =    dataset_id,
            metric =        metric,
            scores =        scores,
            seed =          seed
        )

    # HELPERS ======================================================================================

    @override
    def _rank_(self) -> List[int]:
        """# Sort Indices in Weighted Order According to Specified Metric.

        ## Returns:
            * List[int]:    Ranked indices.
        """
        from numpy  import sign
        from pandas import Series

        # Identify all numeric columns excluding index.
        numerics:       List[str] = [
                                        col for col in self._scores_.columns
                                        if col != "index"
                                        and self._scores_[col].dtype in ("float64", "int64")
                                    ]
        
        # Z-score normalize all numeric columns.
        normalized:     DataFrame = self._scores_[numerics].apply(
                                        lambda col: (col - col.mean()) / col.std()
                                    )
        
        # Compute Pearson correlation of all metrics against anchor.
        correlations:   Series =    normalized.corrwith(
                                        normalized[self._metric_]
                                    ).drop(self._metric_)
        
        # Take absolute value & normalize to sum to 1.
        weights:        Series =    correlations.abs()
        weights =                   weights / weights.sum()

        # Sign-correct each auxiliary metric's z-score before weighting
        signed_aux:     DataFrame = normalized[weights.index].mul(sign(correlations))

        # Compute weighted composite score (anchor gets weight 1.0, others are relative).
        composite:      Series =    normalized[self._metric_] + \
                                    signed_aux.mul(weights).sum(axis = 1)
        
        # Assign composite score and sort.
        return                      self._scores_.assign(composite = composite) \
                                    .sort_values("composite")["index"].tolist()