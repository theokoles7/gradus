"""# gradus.configuration.rank_config

Abstract rank configuration & argument handling protocol.
"""

__all__ = ["RankConfig"]

from argparse                       import ArgumentParser
from typing                         import override

from gradus.configuration.__base__  import Config

class RankConfig(Config):
    """# Rank Configuration & Argument Handler"""

    def __init__(self,
        name:   str,
        help:   str
    ):
        """# Instantiate Rank Configuration & Argument Handler.
        
        ## Args:
            * name  (str):  Rank identifier.
            * help  (str):  Description of rank.
        """
        # Initialize configuration.
        super(RankConfig, self).__init__(
            parser_id =     name,
            parser_help =   help
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Rank Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from gradus.curricula.scope import Scope

        parser.add_argument(
            "--scope",
            dest =      "scope",
            type =      str,
            choices =   [s.value for s in Scope],
            default =   Scope.SAMPLE_WISE.value,
            help =      """Scope over which curriculum is being applied. Defaults to 
                        "sample-wise"."""
        )