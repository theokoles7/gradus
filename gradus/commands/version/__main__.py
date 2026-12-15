"""# gradus.commands.version.main

Main process entry point for `gradus version` command.
"""

__all__ = ["version_entry_point"]

from gradus.commands.version.__args__   import VersionConfig
from gradus.registration                import register_command

@register_command(
    id =        "version",
    config =    VersionConfig
)
def version_entry_point(*args, **kwargs) -> None:
    """# Display Package Version Information."""
    # Deferred import.
    from importlib.metadata import version

    # Display banner.
    print(f"""\
    \r+====================================================+
    \r|  ██████╗ ██████╗  █████╗ ██████╗ ██╗   ██╗███████╗ |
    \r| ██╔════╝ ██╔══██╗██╔══██╗██╔══██╗██║   ██║██╔════╝ |
    \r| ██║  ███╗██████╔╝███████║██║  ██║██║   ██║███████╗ |
    \r| ██║   ██║██╔══██╗██╔══██║██║  ██║██║   ██║╚════██║ |
    \r| ╚██████╔╝██║  ██║██║  ██║██████╔╝╚██████╔╝███████║ |
    \r|  ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝  ╚═════╝ ╚══════╝ |
    \r+____________________________________________________+
    \r| Copyright (C) 2026 Gabriel C. Trahan {f"v{version('gradus')}":>13} |
    \r+====================================================+""")