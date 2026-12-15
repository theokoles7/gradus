"""# gradus.networks

Neural network class implementations & utilities.
"""

__all__ =   [
                # Protocol/Typing
                "Network",
                "NetworkT",

                # ResNet
                "ResNet18",
                "ResNet34",
                "ResNet50",
                "ResNet101",
                "ResNet152",

                # VGG
                "VGG11",
                "VGG13",
                "VGG16",
                "VGG19",
            ]

from gradus.networks.__base__   import Network
from gradus.networks.__type__   import NetworkT

from gradus.networks.resnet     import *
from gradus.networks.vgg        import *