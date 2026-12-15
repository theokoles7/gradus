"""# gradus.policies.type

Type setting/bounding for data policies.
"""

__all__ = ["PolicyT"]

from typing                     import TypeVar

from gradus.policies.__base__   import Policy

# Declare policy type.
PolicyT = TypeVar("PolicyT", bound = Policy)