"""# gradus.datasets.imagenet_1k.split

Hugging Face image split adapter for the ImageNet-1k dataset.
"""

__all__ = ["ImageNetSplit"]

from typing             import Any, Callable, Tuple

from torch.utils.data   import Dataset as t_Dataset

class ImageNetSplit(t_Dataset):
    """# ImageNet-1k Split Adapter

    Adapts a Hugging Face image split to the project's (image, label) dataset protocol.
    """

    def __init__(self,
        data:       Any,
        transform:  Callable[[Any], Any]
    ):
        """# Instantiate ImageNet-1k Split Adapter.

        ## Args:
            * data      (Any):                  Hugging Face dataset split.
            * transform (Callable[[Any], Any]): Image transform applied on retrieval.
        """
        # Define properties.
        self.data:      Any =                   data
        self.transform: Callable[[Any], Any] =  transform

    # DUNDERS ======================================================================================

    def __getitem__(self,
        index:  int
    ) -> Tuple[Any, int]:
        """# Retrieve Transformed Sample.

        ## Args:
            * index (int):  Index of sample being retrieved.

        ## Returns:
            * Tuple[Any, int]:  Transformed image & integer label.
        """
        # Retrieve raw sample.
        sample: Any =   self.data[index]

        # Provide transformed image & label.
        return  self.transform(sample["image"].convert("RGB")), int(sample["label"])

    def __len__(self) -> int:
        """# Split Sample Quantity"""
        return len(self.data)
