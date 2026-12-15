"""# gradus.schedules.root_p.args

Argument definitions & parsing for root-p data schedule.
"""

__all__ = ["RootPConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import ScheduleConfig

class RootPConfig(ScheduleConfig):
    """# Root-P Schedule Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Root-P Schedule Configuration & Argument Handler."""
        # Initialize config.
        super(RootPConfig, self).__init__(
            name =              "root-p",
            help =              """Root-p competence pacing schedule.""",
            subparser_title =   "metric-id",
            subparser_help =    """Metric by which samples will be ranked, enabling pacing over a 
                                curriculum rather than natural order."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Root-P Data Schedule Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from argparse               import _SubParsersAction

        from gradus.registration    import METRIC_REGISTRY
        
        parser.add_argument(
            "--c0",
            dest =      "c0",
            type =      float,
            default =   0.01,
            help =      """Initial competence (fraction of data to begin training with). Defaults to 
                        0.01.."""
        )

        parser.add_argument(
            "--p",
            dest =      "p",
            type =      float,
            default =   2.0,
            help =      """Root exponent controlling growth curve shape. p = 2 (square-root) is the 
                        value used in the original papers. Defaults to 2.0."""
        )

        # Create sub-parser.
        subparser:  _SubParsersAction = self._create_subparser_(parser = parser)

        # Register metrics.
        METRIC_REGISTRY.register_configurations(subparser = subparser)