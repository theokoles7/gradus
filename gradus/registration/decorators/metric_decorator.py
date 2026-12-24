"""# gradus.registration.decorators.metric_decorator

Function annotation decorators for registration of curriculum metrics.
"""

__all__ = ["register_metric"]

from typing                 import Callable, List, Type

from gradus.configuration   import MetricConfig

def register_metric(
    id:     str,
    config: Type["MetricConfig"],
    tags:   List[str] =             []
) -> Callable:
    """# Register Metric.

    ## Args:
        * id        (str):                  Metric identifier.
        * config    (Type[MetricConfig]):   Metric configuration handler.
        * tags      (List[str]):            Taxonomical metric keywords.

    ## Returns:
        * Callable: Registration decorator.
    """
    # Define decorator.
    def decorator(
        cls: Type
    ) -> Type:
        """# Metric Registration Decorator.

        ## Args:
            * cls   (Type): Metric class.
        """
        # Load registry.
        from gradus.registration    import METRIC_REGISTRY

        # Register metric.
        METRIC_REGISTRY.register(
            entry_id =  id,
            cls =       cls,
            config =    config,
            tags =      tags
        )

        # Expose metric class.
        return cls
    
    # Expose decorator.
    return decorator