"""# gradus.schedules.linear.args

Argument definitions & parsing for linear data schedule.
"""

__all__ = ["LinearConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import ScheduleConfig

class LinearConfig(ScheduleConfig):
    """# Linear Schedule Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Linear Schedule Configuration & Argument Handler."""
        # Initialize config.
        super(LinearConfig, self).__init__(
            name =              "linear",
            help =              """Linear pacing schedule.""",
            subparser_title =   "metric-id",
            subparser_help =    """Metric by which samples will be ranked, enabling pacing over a 
                                curriculum rather than natural order."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Linear Data Schedule Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from argparse               import _SubParsersAction

        from gradus.registration    import METRIC_REGISTRY

        parser.add_argument(
            "--start",
            dest =      "start",
            type =      float,
            default =   0.3,
            help =      """Percentage of data that training will commence with, before increasing. 
                        Defaults to 0.3."""
        )

        parser.add_argument(
            "--stop",
            dest =      "stop",
            type =      float,
            default =   1.0,
            help =      """Percentage of data at which pacing will cease. Defaults to 1.0."""
        )

        # Create sub-parser.
        subparser:  _SubParsersAction = self._create_subparser_(parser = parser)

        # Register metrics.
        METRIC_REGISTRY.register_configurations(subparser = subparser)