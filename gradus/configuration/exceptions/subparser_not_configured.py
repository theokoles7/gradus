"""# gradus.configuration.exceptions.subparser_not_configured

Definition & implementation of SubParserNotConfigured error.
"""

__all__ = ["SubParserNotConfiguredError"]

from gradus.configuration.exceptions.__base__   import ConfigurationError

class SubParserNotConfiguredError(ConfigurationError):
    """# Sub-Parser Not Configured Error
    
    Should be raised when attempting to create a sub-parser group within a configuration class whose 
    sub-parser parameters are not defined.
    """

    def __init__(self,
        parser_id:  str
    ):
        """# Instantiate Sub-Parser Not Configured Error.

        ## Args:
            * parser_id (str):  Identifier of entity for whom the configuration class is defined.
        """
        super(SubParserNotConfiguredError, self).__init__(
            f"""Sub-parser parameters not defined for {parser_id} config class"""
        )