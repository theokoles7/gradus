"""# gradus.registration.exceptions.entry_not_found

Definition & implementation of EntryNotFound error.
"""

__all__ = ["EntryNotFoundError"]

from gradus.registration.exceptions.__base__    import RegistrationError

class EntryNotFoundError(RegistrationError):
    """# Entry Not Found Error
    
    Should be raised when attempting to access an entry/entity that is not registered.
    """

    def __init__(self,
        entry_id:       str,
        registry_id:    str
    ):
        """# Instantiate Entry Not Found Error.

        ## Args:
            * entry_id      (str):  Name of entry/entity whose access was attempted.
            * registry_id   (str):  Registry through which access was attempted.
        """
        super(EntryNotFoundError, self).__init__(
            f"""Entry "{entry_id}" not registered in {registry_id} registry"""
        )