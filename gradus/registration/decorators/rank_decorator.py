"""# gradus.registration.decorators.rank_decorator

Function annotation decorators for registration of curriculum ranks.
"""

__all__ = ["register_rank"]

from typing                 import Callable, List, Type

from gradus.configuration   import RankConfig

def register_rank(
    id:     str,
    config: Type["RankConfig"],
    tags:   List[str]
) -> Callable:
    """# Register Curriculum Rank.

    ## Args:
        * id        (str):              Rank identifier.
        * config    (Type[RankConfig]): Rank configuration & argument handler class.
        * tags      (List[str]):        Taxonomical descriptors/key words.

    ## Returns:
        * Callable: Registration decorator.
    """
    def decorator(
        cls:    Type
    ) -> Type:
        """# Rank Registration Decorator.

        ## Args:
            * cls   (Type): Rank class being registered.
        """
        from gradus.registration    import RANK_REGISTRY

        RANK_REGISTRY.register(
            entry_id =  id,
            cls =       cls,
            config =    config,
            tags =      tags
        )

        # Expose rank class.
        return cls

    # Expose decorator.
    return decorator