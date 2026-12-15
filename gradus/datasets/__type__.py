"""# gradus.datasets.type

Type setting/bounding for datasets.
"""

__all__ = ["DatasetT"]

from typing                     import TypeVar

from gradus.datasets.__base__   import Dataset

# Declare dataset type.
DatasetT = TypeVar("DatasetT", bound = Dataset)