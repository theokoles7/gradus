"""# gradus.ranks

Curriculum rank protocol & implementations.
"""

__all__ =   [
                # Protocol/Typing
                "Rank",
                "RankT",

                # Concrete
                "Ascending",
                "Descending",
                "DistanceFromMean",
                "Weighted",
            ]

from gradus.ranks.__base__              import Rank
from gradus.ranks.__type__              import RankT

from gradus.ranks.ascending             import Ascending
from gradus.ranks.descending            import Descending
from gradus.ranks.distance_from_mean    import DistanceFromMean
from gradus.ranks.weighted              import Weighted