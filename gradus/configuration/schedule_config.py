"""# gradus.configuration.schedule_config

Abstract data schedule configuration & argument handling protocol.
"""

__all__ = ["ScheduleConfig"]

from argparse                       import ArgumentParser
from typing                         import Optional, override

from gradus.configuration.__base__  import Config

class ScheduleConfig(Config):
    """# Data Schedule Configuration & Argument Handler"""

    def __init__(self,
        name:               str,
        help:               str,
        subparser_title:    Optional[str] = None,
        subparser_help:     Optional[str] = None
    ):
        """# Instantiate Data Schedule Configuration & Argument Handler.

        ## Args:
            * name              (str):          Data schedule identifier.
            * help              (str):          Description of data schedule.
            * subparser_title   (str | None):   Name attributed to nested sub-parser, if this 
                                                schedule requires further configuration of its own. 
                                                Defaults to None.
            * subparser_help    (str | None):   Description of nested sub-parser's purpose.
        """
        # Initialize configuration.
        super(ScheduleConfig, self).__init__(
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
        """# Define Data Schedule Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        pass