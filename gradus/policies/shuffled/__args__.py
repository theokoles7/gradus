"""# gradus.policies.shuffled.args

Argument definitions & parsing for shuffled training policy.
"""

__all__ = ["ShuffledConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import PolicyConfig

class ShuffledConfig(PolicyConfig):
    """# Shuffled Policy Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Shuffled Policy Configuration & Argument Handler."""
        super(ShuffledConfig, self).__init__(
            name =  "shuffle",
            help =  """Standard, shuffled training."""
        )

    @override
    def _define_arguments_(self, parser: ArgumentParser) -> None:
        """# Define Shuffled Policy Arguments.
        
        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        pass