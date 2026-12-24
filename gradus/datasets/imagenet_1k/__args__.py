"""# gradus.datasets.imagenet_1k.args

Argument definitions & parsing for ImageNet-1k dataset.
"""

__all__ = ["ImageNet1KConfig"]

from gradus.configuration   import DatasetConfig

class ImageNet1KConfig(DatasetConfig):
    """# ImageNet-1k Dataset Configuration & Argument Handler"""

    def __init__(self):
        """# Instantiate ImageNet-1k Dataset Configuration & Argument Handler."""
        # Initialize configuration.
        super(ImageNet1KConfig, self).__init__(
            name =  "imagenet-1k",
            help =  """1.28M 224x224 RGB images in 1,000 classes, downloaded from Hugging Face."""
        )
