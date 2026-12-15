"""# gradus.commands.version

Versioning command module.
"""

__all__ =   [
                # Config
                "VersionConfig",

                # Entry Point
                "version_entry_point",
            ]

from gradus.commands.version.__args__   import VersionConfig
from gradus.commands.version.__main__   import version_entry_point