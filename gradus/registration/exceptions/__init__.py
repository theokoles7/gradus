"""# gradus.registration.exceptions

Registration exceptions/errors.
"""

__all__ =   [
                # Abstract
                "RegistrationError",

                # Concrete
                "DuplicateEntryError",
                "EntryNotFoundError",
                "EntryPointNotConfiguredError",
                "ParserNotConfiguredError",
                "RegistryNotLoadedError",
            ]

from gradus.registration.exceptions.__base__                    import RegistrationError

from gradus.registration.exceptions.duplicate_entry             import DuplicateEntryError
from gradus.registration.exceptions.entry_not_found             import EntryNotFoundError
from gradus.registration.exceptions.entry_point_not_configured  import EntryPointNotConfiguredError
from gradus.registration.exceptions.parser_not_configured       import ParserNotConfiguredError
from gradus.registration.exceptions.registry_not_loaded         import RegistryNotLoadedError