"""# gradus.configuration.metric_config

Abstract metric configuration & argument handling protocol.
"""

__all__ = ["MetricConfig"]

from argparse                       import ArgumentParser
from typing                         import override

from gradus.configuration.__base__  import Config

class MetricConfig(Config):
    """# Curriculum Metric Configuration & Argument Handler"""

    def __init__(self,
        name:   str,
        help:   str
    ):
        """# Instantiate Curriculum Metric Configuration & Argument Handler.

        ## Args:
            * name  (str):  Metric identifier.
            * help  (str):  Description of metric.
        """
        # Initialize configuration.
        super(MetricConfig, self).__init__(
            parser_id =         name,
            parser_help =       help,
            subparser_title =   "rank-id",
            subparser_help =    """Ranking by which samples will be sorted."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Metric Arguments.
        
        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from argparse               import _SubParsersAction

        from gradus.registration    import RANK_REGISTRY
        
        # Create subparser.
        subparser:  _SubParsersAction = self._create_subparser_(parser = parser)

        # Register ranks.
        RANK_REGISTRY.register_configurations(subparser = subparser)