"""# gradus.configuration.policy_config

Abstract data policy configuration & argument handling protocol.
"""

__all__ = ["PolicyConfig"]

from argparse                       import ArgumentParser
from typing                         import Optional, override

from gradus.configuration.__base__  import Config

class PolicyConfig(Config):
    """# Data Policy Configuration & Argument Handler"""

    def __init__(self,
        name:               str,
        help:               str,
        subparser_title:    Optional[str] = None,
        subparser_help:     Optional[str] = None
    ):
        """# Instantiate Data Policy Configuration & Argument Handler.

        ## Args:
            * name              (str):          Data policy identifier.
            * help              (str):          Description of data policy.
            * subparser_title   (str | None):   Name attributed to nested sub-parser, if this policy 
                                                requires further configuration of its own. Defaults 
                                                to None.
            * subparser_help    (str | None):   Description of nested sub-parser's purpose. Defaults 
                                                to None.
        """
        # Initialize configuration.
        super(PolicyConfig, self).__init__(
            parser_id =         name,
            parser_help =       help,
            subparser_title =   subparser_title,
            subparser_help =    subparser_help
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Data Policy Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        pass