"""# gradus.registration.entries.base

Abstract registration entry protocol.
"""

__all__ = ["Entry"]

from abc                            import ABC
from argparse                       import _SubParsersAction
from logging                        import Logger
from typing                         import Callable, List, Optional

from gradus.configuration           import ConfigT
from gradus.registration.exceptions import ParserNotConfiguredError
from gradus.utilities               import get_logger

class Entry(ABC):
    """# Abstract Registration Entry"""

    def __init__(self,
        id:             str,
        config:         Optional[ConfigT] =     None,
        entry_point:    Optional[Callable] =    None,
        tags:           Optional[List[str]] =   None
    ):
        """# Instantiate Registration Entry.

        ## Args:
            * id            (str):              Entry identifier (seminal entity).
            * config        (ConfigT | None):   Configuration & argument handler class.
            * entry_point   (Callable | None):  Main process entry point.
            * tags          (List[str] | None): Taxonomical descriptors/key words.
        """
        # Define properties.
        self._id_:          str =                   id
        self._tags_:        List[str] =             tags if tags else []
        self._config_:      Optional[ConfigT] =     config
        self._entry_point_: Optional[Callable] =    entry_point

        # Initialize logger.
        self.__logger__:    Logger =                get_logger(f"{self._id_}-entry")

        # Debug initialization.
        self.__logger__.debug(f"Initialized {self}")

    # PROPERTIES ===================================================================================

    @property
    def config(self) -> Optional[ConfigT]:
        """# Configuration & Argument Handler Class"""
        return self._config_

    @property
    def entry_point(self) -> Optional[Callable]:
        """# Main Process Entry Point"""
        return self._entry_point_

    @property
    def id(self) -> str:
        """# Registration Entry Identifier"""
        return self._id_

    @property
    def tags(self) -> List[str]:
        """# Taxonomical Descriptors/Key Words"""
        return self._tags_

    # METHODS ======================================================================================

    def has_tag(self,
        tag:    str
    ) -> bool:
        """# Tag is Attributed to Registered Entity?

        ## Args:
            * tag   (str):  Tag being queried.

        ## Returns:
            * bool: True, if tag is attributed to registered entity.
        """
        # Debug query.
        self.__logger__.debug(f"{tag} attributed to {self._id_}? {tag in self._tags_}")

        # Fulfill query.
        return tag in self._tags_

    def register_configuration(self,
        subparser:  _SubParsersAction
    ) -> None:
        """# Register Configuration & Argument Handler.

        ## Args:
            * subparser (_SubParsersAction):    Sub-parser group of parent under which this entry's 
                                                configuration will be registered.

        ## Raises:
            * ParserNotConfiguredError: If entry was not registered with a configuration & argument 
                                        handler.
        """
        # If entry was not registered with a configuration, report error.
        if self._config_ is None: raise ParserNotConfiguredError(entry_id = self._id_)

        # Debug registration.
        self.__logger__.debug(f"Registering {self} configuration under {subparser.dest}")

        # Register configuration.
        self._config_.register_as_command(subparser = subparser)

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Registration Entry Object Representation"""
        return f"""<Entry(id = {self._id_}, config = {self._config_}, tags = {self._tags_})>"""