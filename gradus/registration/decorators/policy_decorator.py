"""# gradus.registration.decorators.policy_decorator

Function annotation decorators for registration of data policies.
"""

__all__ = ["register_policy"]

from typing                 import Callable, List, Optional, Type

from gradus.configuration   import PolicyConfig

def register_policy(
    id:     str,
    config: Type["PolicyConfig"],
    tags:   Optional[List[str]] =   None
) -> Callable:
    """# Register Data Policy.

    ## Args:
        * id        (str):                  Data policy identifier.
        * config    (Type[PolicyConfig]):   Data policy configuration & argument handler class.
        * tags      (List[str]):            Taxonomical descriptors/key words.

    ## Returns:
        * Callable: Registration decorator.
    """
    def decorator(
        cls:    Type
    ) -> Type:
        """# Data Policy Registration Decorator.

        ## Args:
            * cls   (Type): Data policy class being registered.
        """
        # Load registry.
        from gradus.registration    import POLICY_REGISTRY

        # Register data policy.
        POLICY_REGISTRY.register(
            entry_id =  id,
            cls =       cls,
            config =    config,
            tags =      tags
        )

        # Expose data policy class.
        return cls

    # Expose decorator.
    return decorator