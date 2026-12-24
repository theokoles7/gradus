"""# gradus.registration.exceptions.parser_not_configured

Definition & implementation of ParserNotConfigured error.
"""

__all__ = ["ParserNotConfiguredError"]

from gradus.registration.exceptions.__base__    import RegistrationError

class ParserNotConfiguredError(RegistrationError):
    """# Parser Not Configured Error
    
    Should be raised when attempting to register arguments for an entry who was not configured with 
    a parser handler.
    """

    def __init__(self,
        entry_id:   str
    ):
        """# Instantiate Parser Not Configured Error.

        ## Args:
            * entry_id  (str):  Entry/entity whose argument parser registration was attempted.
        """
        super(ParserNotConfiguredError, self).__init__(
            f"""Entry "{entry_id}" was not registered with an argument parser handler"""
        )