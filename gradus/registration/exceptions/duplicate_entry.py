"""# gradus.registration.exceptions.duplicate_entry

Definition & implementation of DuplicateEntry error.
"""

__all__ = ["DuplicateEntryError"]

from gradus.registration.exceptions.__base__    import RegistrationError

class DuplicateEntryError(RegistrationError):
    """# Duplicate Entry Error

    Should be raised when attempting to register an entry/entity that is already registered.
    """

    def __init__(self,
        entry_id:       str,
        registry_id:    str
    ):
        """# Instantiate Duplicate Entry Error.

        ## Args:
            * entry_id      (str):  Name of entry whose registration was attempted.
            * registry_id   (str):  Registry through which registration was attempted.
        """
        super(DuplicateEntryError, self).__init__(
            f"""Entry "{entry_id}" is already registered in {registry_id} registry"""
        )