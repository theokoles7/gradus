"""# gradus.commands.generate_samples

Sample image generation command module.
"""

__all__ =   [
    # Config
    "GenerateSamplesConfig",

    # Entry Point
    "generate_samples_entry_point",
]

from gradus.commands.generate_samples.__args__  import GenerateSamplesConfig
from gradus.commands.generate_samples.__main__  import generate_samples_entry_point