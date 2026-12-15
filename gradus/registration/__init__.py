"""# gradus.registration

Registry systems & utilities.
"""

__all__ =   [
                # Registries
                "COMMAND_REGISTRY",
                "DATASET_REGISTRY",
                "METRIC_REGISTRY",
                "NETWORK_REGISTRY",
                "POLICY_REGISTRY",
                "RANK_REGISTRY",
                "SCHEDULE_REGISTRY",

                # Decorators
                "register_command",
                "register_dataset",
                "register_metric",
                "register_network",
                "register_policy",
                "register_rank",
                "register_schedule",
            ]

from gradus.registration.decorators import *
from gradus.registration.registries import *

# Instantiate registries.
COMMAND_REGISTRY:   CommandRegistry =   CommandRegistry()
DATASET_REGISTRY:   DatasetRegistry =   DatasetRegistry()
METRIC_REGISTRY:    MetricRegistry =    MetricRegistry()
NETWORK_REGISTRY:   NetworkRegistry =   NetworkRegistry()
POLICY_REGISTRY:    PolicyRegistry =    PolicyRegistry()
RANK_REGISTRY:      RankRegistry =      RankRegistry()
SCHEDULE_REGISTRY:  ScheduleRegistry =  ScheduleRegistry()