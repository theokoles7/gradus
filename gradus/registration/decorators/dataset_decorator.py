"""# gradus.registration.decorators.dataset_decorator

Function annotation decorators for registration of datasets.
"""

__all__ = ["register_dataset"]

from typing                 import Callable, List, Type

from gradus.configuration   import DatasetConfig

def register_dataset(
    id:     str,
    config: Type["DatasetConfig"],
    tags:   List[str] =             []
) -> Callable:
    """# Register Dataset.

    ## Args:
        * id        (str):                  Dataset identifier/parser ID.
        * config    (Type[DatasetConfig]):  Dataset's configuration & argument handler class.
        * tags      (List[str]):            Taxonomical dataset keywords.

    ## Returns:
        * Callable: Registration decorator.
    """
    # Define decorator.
    def decorator(
        cls: Type
    ) -> Type:
        """# Dataset Registration Decorator.

        ## Args:
            * cls   (Type): Dataset class being registered.
        """
        # Load registry.
        from gradus.registration    import DATASET_REGISTRY

        # Register dataset.
        DATASET_REGISTRY.register(
            entry_id =  id,
            cls =       cls,
            config =    config,
            tags =      tags
        )

        # Expose dataset class.
        return cls

    # Expose decorator.
    return decorator