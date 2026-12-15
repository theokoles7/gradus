"""# gradus.registration.entries.type

Type setting/bounding for registration entry.
"""

__all__ = ["EntryT"]

from typing                                 import TypeVar

from gradus.registration.entries.__base__   import Entry

# Declare registration entry type.
EntryT = TypeVar("EntryT", bound = Entry)