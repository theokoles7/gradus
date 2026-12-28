"""# gradus.registration.decorators

Function annotation decorators for registration of components.
"""

__all__ =   [
                "register_command",
                "register_dataset",
                "register_metric",
                "register_network",
                "register_policy",
                "register_rank",
                "register_schedule",
                "register_telemetry",
            ]

from gradus.registration.decorators.command_decorator   import register_command
from gradus.registration.decorators.dataset_decorator   import register_dataset
from gradus.registration.decorators.metric_decorator    import register_metric
from gradus.registration.decorators.network_decorator   import register_network
from gradus.registration.decorators.policy_decorator    import register_policy
from gradus.registration.decorators.rank_decorator      import register_rank
from gradus.registration.decorators.schedule_decorator  import register_schedule
from gradus.registration.decorators.telemetry_decorator import register_telemetry