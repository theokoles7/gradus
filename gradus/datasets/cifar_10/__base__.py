"""# gradus.datasets.cifar_10.base

CIFAR-10 dataset implementation.
"""

__all__ = ["CIFAR_10"]

from gradus.datasets.__base__           import Dataset

from torchvision.datasets               import CIFAR10
from torchvision.transforms             import Compose, Normalize, RandomCrop, RandomHorizontalFlip, \
                                               ToTensor

from gradus.datasets.cifar_10.__args__  import CIFAR10Config
from gradus.registration                import register_dataset

@register_dataset(
    id =        "cifar-10",
    config =    CIFAR10Config,
    tags =      ["rgb"]
)
class CIFAR_10(Dataset):
    """# CIFAR-10 Dataset
    
    60,000 32x32 RGB images in 10 classes (50k train, 10k test).
    
    Reference: https://cave.cs.toronto.edu/kriz/cifar.html
    """

    def __init__(self,
        epochs:         int,
        root:           str =   ".cache/data",
        batch_size:     int =   128,
        shuffle:        bool =  False,
        max_workers:    int =   0,
        seed:           int =   1,
        **kwargs
    ):
        """# Instantiate CIFAR-10 Dataset.

        ## Args:
            * epochs        (int):  Number of epochs for which training will be conducted. Defaults 
                                    to 128.
            * root          (str):  Path at/from which datasets will be downloaded/retrieved.
            * batch_size    (int):  Number of samples to include in each training batch.
            * shuffle       (bool): Shuffle training samples on each epoch. Defaults to False.
            * max_workers   (int):  Maximum number of workers allocated to data preprocessing. 
                                    Defaults to max system core count.
            * seed          (int):  Random number generation seed. Defaults to 1.
        """
        # Initialize dataset.
        super(CIFAR_10, self).__init__(
            dataset_id =    "cifar-10",
            train_data =    CIFAR10(
                                root =      root,
                                train =     True,
                                transform = Compose([
                                                # Randomly crop with padding.
                                                RandomCrop(size = 32, padding = 4),

                                                # Randomly flip horizontally.
                                                RandomHorizontalFlip(),

                                                # Convert images to tensors.
                                                ToTensor(),

                                                # Normalize pixel values.
                                                Normalize(
                                                    mean =  (0.4914, 0.4822, 0.4465),
                                                    std =   (0.2023, 0.1994, 0.2010)
                                                )
                                            ]),
                                download =  True
                            ),
            test_data =     CIFAR10(
                                root =      root,
                                train =     False,
                                transform = Compose([
                                                # Convert images to tensors.
                                                ToTensor(),

                                                # Normalize pixel values.
                                                Normalize(
                                                    mean =  (0.4914, 0.4822, 0.4465),
                                                    std =   (0.2023, 0.1994, 0.2010)
                                                )
                                            ]),
                                download =  True
                            ),
            batch_size =    batch_size,
            shuffle =       shuffle,
            max_workers =   max_workers,
            epochs =        epochs,
            seed =          seed,
            **kwargs
        )