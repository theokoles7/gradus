"""# gradus.policies.static.args

Argument definitions & parsing for static training policy.
"""

__all__ = ["StaticConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import PolicyConfig

class StaticConfig(PolicyConfig):
    """# Static Policy Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate Static Policy Configuration & Argument Handler."""
        super(StaticConfig, self).__init__(
            name =              "static",
            help =              """Static, full-dataset training - no reordering, no 
                                reshuffling.""",
            subparser_title =   "metric-id",
            subparser_help =    """Metric by which samples will be ranked, enabling a 
                                curriculum."""
        )

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Static Policy Arguments.
        
        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from argparse               import _SubParsersAction

        from gradus.registration    import METRIC_REGISTRY

        # Create subparser.
        subparser:  _SubParsersAction = self._create_subparser_(parser = parser)

        # Register metrics.
        METRIC_REGISTRY.register_configurations(subparser = subparser)