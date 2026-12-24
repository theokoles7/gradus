"""# gradus.registration.registries.type

Type setting/bounding for registry system.
"""

__all__ = ["RegistryT"]

from typing                                     import TypeVar

from gradus.registration.registries.__base__    import Registry

# Declare registry type.
RegistryT = TypeVar("RegistryT", bound = Registry)