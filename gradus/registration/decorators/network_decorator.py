"""# gradus.registration.decorators.network_decorator

Function annotation decorators for registration of neural networks.
"""

__all__ = ["register_network"]

from typing                 import Callable, List, Type

from gradus.configuration   import NetworkConfig

def register_network(
    id:     str,
    config: Type["NetworkConfig"],
    tags:   List[str] =             []
) -> Callable:
    """# Register Neural Network.

    ## Args:
        * id        (str):                  Network identifier/parser ID.
        * config    (Type[NetworkConfig]):  Network's configuration & argument handler class.
        * tags      (List[str]):            Taxonomical network keywords.

    ## Returns:
        * Callable: Registration decorator.
    """
    def decorator(
        cls:    Type
    ) -> Type:
        """# Network Registration Decorator.

        ## Args:
            * cls   (Type): Network class being registered.
        """
        # Load registry.
        from gradus.registration    import NETWORK_REGISTRY

        # Register neural network.
        NETWORK_REGISTRY.register(
            entry_id =  id,
            cls =       cls,
            config =    config,
            tags =      tags
        )

        # Expose neural network class.
        return cls

    # Expose decorator.
    return decorator