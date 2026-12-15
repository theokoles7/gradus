"""# gradus.commands.train

Training command module.
"""

__all__ =   [
                # Config
                "TrainConfig",

                # Entry Point
                "train_entry_point",
            ]

from gradus.commands.train.__args__ import TrainConfig
from gradus.commands.train.__main__ import train_entry_point