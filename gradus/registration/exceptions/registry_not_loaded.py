"""# gradus.registration.exceptions.registry_not_loaded

Definition & implementation of RegistryNotLoaded error.
"""

__all__ = ["RegistryNotLoadedError"]

from gradus.registration.exceptions.__base__    import RegistrationError

class RegistryNotLoadedError(RegistrationError):
    """# Registry Not Loaded Error

    Should be raised when attempting to access a registry whose modules have not been loaded yet.
    """

    def __init__(self,
        registry_id:    str
    ):
        """# Instantiate Registry Not Loaded Error.

        ## Args:
            * registry_id   (str):  Registry who is not yet loaded.
        """
        super(RegistryNotLoadedError, self).__init__(
            f"""Operation attempted requires that the {registry_id} registry is loaded"""
        )