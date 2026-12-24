"""# gradus.metrics.complexity.edge_density.args

Argument definitions & parsin for edge-density metric.
"""

__all__ = ["EdgeDensityConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import MetricConfig

class EdgeDensityConfig(MetricConfig):
    """# Edge Density Metric Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Edge Density Metric Configuration & Argument Handler"""
        super(EdgeDensityConfig, self).__init__(
            name =  "edge-density",
            help =  """Edge density via Canny edge detection."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Edge Density Computation Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        # Define --low argument.
        parser.add_argument(
            "--low", "-L",
            dest =      "low",
            type =      int,
            default =   100,
            help =      """Canny low theshold. Defaults to 100."""
        )

        # Define --high argument.
        parser.add_argument(
            "--high", "-H",
            dest =      "high",
            type =      int,
            default =   200,
            help =      """Canny high threshold. Defaults to 200."""
        )

        # Define generic metric arguments.
        super(EdgeDensityConfig, self)._define_arguments_(parser = parser)