"""# gradus.commands.score_dataset

Dataset scoring command module.
"""

__all__ =   [
    # Config
    "ScoreDatasetConfig",

    # Entry Point
    "score_dataset_entry_point",
]

from gradus.commands.score_dataset.__args__ import ScoreDatasetConfig
from gradus.commands.score_dataset.__main__ import score_dataset_entry_point