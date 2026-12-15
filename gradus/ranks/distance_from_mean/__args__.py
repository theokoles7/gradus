"""# gradus.ranks.distance_from_mean.args

Argument definitions & parsing for distance-from-mean rank.
"""

__all__ = ["DistanceFromMeanConfig"]

from gradus.configuration   import RankConfig

class DistanceFromMeanConfig(RankConfig):
    """# Distance from Mean Rank Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Distance from Mean Rank Configuration & Argument Handler."""
        # Initialize config.
        super(DistanceFromMeanConfig, self).__init__(
            name =  "distance-from-mean",
            help =  """Sorts samples by distance from mean metric score."""
        )