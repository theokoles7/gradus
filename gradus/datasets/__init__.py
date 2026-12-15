"""# gradus.datasets

Dataset protocols & implementations module.
"""

__all__ =   [
    # Protocol/Typing
    "Dataset",
    "DatasetT",

    # Concrete
    "CIFAR_10",
    "CIFAR_100",
    "ImageNet",
    "ImageNet1K",
]

from gradus.datasets.__base__       import Dataset
from gradus.datasets.__type__       import DatasetT

from gradus.datasets.cifar_10       import *
from gradus.datasets.cifar_100      import *
from gradus.datasets.imagenet       import *
from gradus.datasets.imagenet_1k    import *