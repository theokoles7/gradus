"""# gradus.datasets.imagenet.base

ImageNet (ILSVRC 2012) dataset implementation.
"""

__all__ = ["ImageNet"]

from functools                          import cached_property
from typing                             import List, override

from torchvision.datasets               import ImageNet as tv_ImageNet
from torchvision.transforms             import Compose, Normalize, RandomCrop,  \
                                               RandomHorizontalFlip, Resize, ToTensor

from gradus.datasets.imagenet.__args__  import ImageNetConfig
from gradus.datasets.__base__           import Dataset
from gradus.registration                import register_dataset

@register_dataset(
    id =        "imagenet",
    config =    ImageNetConfig,
    tags =      ["rgb"]
)
class ImageNet(Dataset):
    """# ImageNet Dataset

    1.28M training images and 50k validation images across 1,000 classes.

    Requires manual download from https://image-net.org/challenges/LSVRC/2012/2012-downloads.php.
    Place the following files in the root directory before first use:

        * ILSVRC2012_devkit_t12.tar.gz
        * ILSVRC2012_img_train.tar
        * ILSVRC2012_img_val.tar

    Torchvision will extract these automatically on first instantiation.

    Reference: https://www.image-net.org/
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
        """# Instantiate ImageNet Dataset.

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
        super(ImageNet, self).__init__(
            dataset_id =    "imagenet",
            train_data =    tv_ImageNet(
                                root =      root,
                                split =     "train",
                                transform = Compose([
                                                # Resize to 256x256.
                                                Resize(size = 256),

                                                # Randomly crop with padding.
                                                RandomCrop(size = 224, padding = 4),

                                                # Randomly flip horizontally.
                                                RandomHorizontalFlip(),

                                                # Convert images to tensors.
                                                ToTensor(),

                                                # Normalize pixel values.
                                                Normalize(
                                                    mean =  (0.485, 0.456, 0.406),
                                                    std =   (0.229, 0.224, 0.225)
                                                )
                                            ])
                            ),
            test_data =     tv_ImageNet(
                                root =      root,
                                split =     "val",
                                transform = Compose([
                                                # Convert images to tensors.
                                                ToTensor(),

                                                # Normalize pixel values.
                                                Normalize(
                                                    mean =  (0.485, 0.456, 0.406),
                                                    std =   (0.229, 0.224, 0.225)
                                                )
                                            ])
                            ),
            batch_size =    batch_size,
            shuffle =       shuffle,
            max_workers =   max_workers,
            epochs =        epochs,
            seed =          seed,
            **kwargs
        )

    # PROPERTIES ===================================================================================

    @override
    @cached_property
    def classes(self) -> List[str]:
        """# Classification Classes"""
        return [c[0] for c in self._train_data_.classes]