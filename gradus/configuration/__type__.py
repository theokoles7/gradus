"""# gradus.configuration.type

Type setting/bounding for configuration components.
"""

__all__ =   ["ConfigT",]

from typing                         import TypeVar

from gradus.configuration.__base__  import Config

# Declare generic config type.
ConfigT = TypeVar("ConfigT", bound = Config)