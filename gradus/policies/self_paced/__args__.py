"""# gradus.policies.self_paced.args

Argument definitions & parsing for self-paced training policy.
"""

__all__ = ["SelfPacedConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import PolicyConfig

class SelfPacedConfig(PolicyConfig):
    """# Self-Paced Policy Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Self-Paced Policy Configuration & Argument Handler"""
        # Initialize policy config.
        super(SelfPacedConfig, self).__init__(
            name =  "self-paced",
            help =  """Self-paced learning (Kumar et al., NeurIPS 2010) - per-sample loss decides 
                    inclusion, growing threshold each epoch."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Self-Paced Policy Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        parser.add_argument(
            "--warmup-epochs",
            dest =      "warmup_epochs",
            type =      int,
            default =   2,
            help =      """Epochs of full-dataset training before self-paced restriction begins. 
                        Defaults to 2."""
        )

        parser.add_argument(
            "--mu",
            dest =      "mu",
            type =      float,
            default =   1.3,
            help =      """Growth factor applied to the inclusion threshold each epoch after 
                        warm-up. Defaults to 1.3."""
        )