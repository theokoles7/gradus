"""# gradus.registration.decorators.telemetry_decorator

Function annotation decorators for registration of sample-wise telemetry signals.
"""

__all__ = ["register_telemetry"]

from typing import Callable

def register_telemetry(
    id: str
) -> Callable:
    """# Register Sample-Wise Telemetry Signal.

    ## Args:
        * id    (str):  Telemetry signal identifier.

    ## Returns:
        * Callable: Registration decorator.
    """
    # Define decorator.
    def decorator(
        entry_point:    Callable
    ) -> Callable:
        """# Telemetry Registration Decorator.

        ## Arg & Return:
            * entry_point   (Callable): Sample-wise telemetry computation function.
        """
        # Load registry.
        from gradus.registration    import TELEMETRY_REGISTRY

        # Register telemetry signal.
        TELEMETRY_REGISTRY.register(
            entry_id =      id,
            entry_point =   entry_point
        )

        # Expose entry point.
        return entry_point

    # Expose decorator.
    return decorator