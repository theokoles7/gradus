"""# gradus.networks.resnet.blocks

Residual neural network block component architectures.
"""

__all__ =   [
                # Typing
                "BlockT",

                # Concrete
                "ResNetBlock",
                "ResNetBottleneck",
            ]

from gradus.networks.resnet.blocks.__type__     import BlockT

from gradus.networks.resnet.blocks.block        import ResNetBlock
from gradus.networks.resnet.blocks.bottleneck   import ResNetBottleneck