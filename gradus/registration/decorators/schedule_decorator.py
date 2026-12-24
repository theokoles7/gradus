"""# gradus.registration.decorators.schedule_decorator

Function annotation decorators for registration of curriculum schedules.
"""

__all__ = ["register_schedule"]

from typing                 import Callable, List, Optional, Type

from gradus.configuration   import ScheduleConfig

def register_schedule(
    id:     str,
    config: Type["ScheduleConfig"],
    tags:   Optional[List[str]] =   None
) -> Callable:
    """# Register Curriculum Schedule.

    ## Args:
        * id        (str):                  Schedule identifier.
        * config    (Type[ScheduleConfig]): Data schedule configuration & argument handler.
        * tags      (List[str]):            Taxonomical descriptors/key words.

    ## Returns:
        * Callable: Registration decorator.
    """
    def decorator(
        cls:    Type
    ) -> Type:
        """# Schedule Registration Decorator.

        ## Args:
            * cls   (Type): Schedule class being registered.
        """
        from gradus.registration    import SCHEDULE_REGISTRY

        SCHEDULE_REGISTRY.register(
            entry_id =  id,
            cls =       cls,
            config =    config,
            tags =      tags
        )

        # Expose schedule class.
        return cls

    # Expose decorator.
    return decorator