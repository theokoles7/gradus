"""# gradus.configuration.exceptions

Configuration & argument handling exceptions/errors.
"""

__all__ =   [
                # Abstract
                "ConfigurationError",

                # Concrete
                "SubParserNotConfiguredError",
            ]

from gradus.configuration.exceptions.__base__                   import ConfigurationError
from gradus.configuration.exceptions.subparser_not_configured   import SubParserNotConfiguredError