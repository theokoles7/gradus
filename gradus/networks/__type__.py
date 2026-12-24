"""# gradus.networks.type

Type setting/bounding for neural networks.
"""

__all__ = ["NetworkT"]

from typing                     import TypeVar

from gradus.networks.__base__   import Network

# Declare neural network type.
NetworkT = TypeVar("NetworkT", bound = Network)