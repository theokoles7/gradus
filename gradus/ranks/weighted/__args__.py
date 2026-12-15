"""# gradus.ranks.weihted.args

Argument definitions & parsing for weighted rank.
"""

__all__ = ["WeightedConfig"]

from gradus.configuration   import RankConfig

class WeightedConfig(RankConfig):
    """# Weighted Rank Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Weighted Rank Configuration & Argument Handler"""
        # Initialize config.
        super(WeightedConfig, self).__init__(
            name =  "weighted",
            help =  """Sorts samples by weighted composite of correlated metric scores."""
        )