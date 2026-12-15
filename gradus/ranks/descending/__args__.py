"""# gradus.ranks.descending.args

Argument definitions & parsing for descending rank.
"""

__all__ = ["DescendingConfig"]

from gradus.configuration   import RankConfig

class DescendingConfig(RankConfig):
    """# Descending Rank Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Descending Rank Configuration & Argument Handler"""
        # Initialize config.
        super(DescendingConfig, self).__init__(
            name =  "descending",
            help =  """Sorts samples in descending order of metric score."""
        )