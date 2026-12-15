"""# gradus.datasets.imagenet_1k.base

ImageNet-1k dataset implementation.
"""

__all__ = ["ImageNet1K"]

from functools                              import cached_property
from typing                                 import List, override

from datasets                               import DatasetDict, load_dataset
from huggingface_hub                        import HfApi
from torchvision.transforms                 import CenterCrop, Compose, Normalize,                  \
                                                   RandomHorizontalFlip, RandomResizedCrop, Resize, \
                                                   ToTensor

from gradus.datasets.__base__               import Dataset
from gradus.datasets.imagenet_1k.__args__   import ImageNet1KConfig
from gradus.datasets.imagenet_1k.split      import ImageNetSplit
from gradus.registration                    import register_dataset

@register_dataset(
    id =        "imagenet-1k",
    config =    ImageNet1KConfig,
    tags =      ["rgb", "large-scale"]
)
class ImageNet1K(Dataset):
    """# ImageNet-1k Dataset

    1.28M training images across 1,000 classes, downloaded from Hugging Face. A reproducible,
    stratified holdout is carved from the labeled training split for validation, since the public
    Hugging Face mirror does not expose the canonical ILSVRC 2012 validation split.

    Reference: https://huggingface.co/datasets/ILSVRC/imagenet-1k
    """

    def __init__(self,
        epochs:             int,
        root:               str =   ".cache/data",
        batch_size:         int =   128,
        shuffle:            bool =  False,
        max_workers:        int =   0,
        seed:               int =   1,
        validation_size:    float = 0.1,
        **kwargs
    ):
        """# Instantiate ImageNet-1k Dataset.

        ## Args:
            * epochs            (int):      Number of epochs for which training will be conducted.
            * root              (str):      Path at/from which datasets will be 
                                            downloaded/retrieved.
            * batch_size        (int):      Number of samples to include in each training batch.
            * shuffle           (bool):     Shuffle training samples on each epoch. Defaults to 
                                            False.
            * max_workers       (int):      Maximum number of workers allocated to data 
                                            preprocessing. Defaults to max system core count.
            * seed              (int):      Random number generation seed. Defaults to 1.
            * validation_size   (float):    Fraction of labeled training data held out, stratified 
                                            by class, for validation. Defaults to 0.1.
        """
        # If validation size is invalid...
        if not 0.0 < validation_size < 1.0:

            # Report error.
            raise ValueError("validation_size must be greater than 0 and less than 1")

        # Resolve pinned dataset revision, for reproducibility.
        revision:       str =           HfApi(token = True).dataset_info("ILSVRC/imagenet-1k").sha

        # Load labeled training split.
        dataset:        DatasetDict =   load_dataset(
                                            path =      "ILSVRC/imagenet-1k",
                                            revision =  revision,
                                            split =     "train",
                                            cache_dir = f"{root}/imagenet-1k",
                                            token =     True
                                        )

        # Extract classification class names.
        self._classes_: List[str] =     dataset.features["label"].names

        # Carve stratified training/validation split.
        splits =    dataset.train_test_split(
                        test_size =             validation_size,
                        seed =                  seed,
                        stratify_by_column =    "label"
                    )

        # Initialize dataset.
        super(ImageNet1K, self).__init__(
            dataset_id =    "imagenet-1k",
            train_data =    ImageNetSplit(
                                data =      splits["train"],
                                transform = Compose([
                                                # Randomly crop & resize.
                                                RandomResizedCrop(size = 224),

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
            test_data =     ImageNetSplit(
                                data =      splits["test"],
                                transform = Compose([
                                                # Resize to 256x256.
                                                Resize(size = 256),

                                                # Center crop to 224x224.
                                                CenterCrop(size = 224),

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
        return self._classes_
