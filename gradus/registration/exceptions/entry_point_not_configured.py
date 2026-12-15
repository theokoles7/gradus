"""# gradus.registration.exceptions.entry_point_not_configured

Definition & implementation of EntryPointNotConfigured error.
"""

__all__ = ["EntryPointNotConfiguredError"]

from gradus.registration.exceptions.__base__    import RegistrationError

class EntryPointNotConfiguredError(RegistrationError):
    """# Entry Point Not Configured Error
    
    Should be raised when attempting to dispatch to an entry/entity that has no entry point 
    configured.
    """

    def __init__(self,
        entry_id:   str
    ):
        """# Instantiate Entry Point Not Configured Error.

        ## Args:
            * entry_id  (str):  Entry to whom dispatching was attempted.
        """
        super(EntryPointNotConfiguredError, self).__init__(
            f"""Entry "{entry_id}" was not registered with an entry point"""
        )  