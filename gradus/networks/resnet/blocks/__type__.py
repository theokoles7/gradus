"""# gradus.networks.resnet.blocks.type

Type setting/bounding for residual neural network blocks.
"""

__all__ = ["BlockT"]

from typing                                     import TypeVar, Union

from gradus.networks.resnet.blocks.block        import ResNetBlock
from gradus.networks.resnet.blocks.bottleneck   import ResNetBottleneck

BlockT = TypeVar("BlockT", bound = Union[ResNetBlock, ResNetBottleneck])