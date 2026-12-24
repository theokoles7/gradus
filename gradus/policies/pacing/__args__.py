"""# gradus.policies.pacing.args

Argument definitions & parsing for pacing data policy.
"""

__all__ = ["PacingConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import PolicyConfig

class PacingConfig(PolicyConfig):
    """# Pacing Policy Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Pacing Policy Configuration & Argument Handler."""
        # Initialize config.
        super(PacingConfig, self).__init__(
            name =              "pacing",
            help =              """Schedule-driven pacing policy.""",
            subparser_title =   "schedule-id",
            subparser_help =    """Identifier of schedule used to compute pacing fraction."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Pacing Policy Arguments.

        Pacing has no hyperparameters of its own - it nests a schedule-id selection, whose own
        configuration supplies the actual pacing parameters.
        
        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from argparse            import _SubParsersAction
        from gradus.registration import SCHEDULE_REGISTRY

        # Create sub-parser.
        subparser:  _SubParsersAction = self._create_subparser_(parser = parser)

        # Register schedules.
        SCHEDULE_REGISTRY.register_configurations(subparser = subparser)