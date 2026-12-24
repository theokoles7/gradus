"""# gradus.ranks.ascending.args

Argument definitions & parsing for ascending rank.
"""

__all__ = ["AscendingConfig"]

from gradus.configuration   import RankConfig

class AscendingConfig(RankConfig):
    """# Ascending Rank Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Ascending Rank Configuration & Argument Handler"""
        # Initialize config.
        super(AscendingConfig, self).__init__(
            name =  "ascending",
            help =  """Sorts samples in ascending order of metric score."""
        )