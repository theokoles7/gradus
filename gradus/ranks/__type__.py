"""# gradus.ranks.type

Type setting/bounding for curriculum ranks.
"""

__all__ = ["RankT"]

from typing                 import TypeVar

from gradus.ranks.__base__  import Rank

# Declare rank type.
RankT = TypeVar("RankT", bound = Rank)