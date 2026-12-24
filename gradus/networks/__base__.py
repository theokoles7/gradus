"""# gradus.networks.base

Abstract neural network protocol.
"""

__all__ = ["Network"]

from abc                import ABC
from logging            import Logger
from pathlib            import Path
from typing             import Any, Dict, Union

from torch.nn           import Module

from gradus.utilities   import get_logger

class Network(Module, ABC):
    """# Abstract Neural Network"""

    def __init__(self,
        network_id: str,
        **kwargs
    ):
        """# Instantiate Neural Network.

        ## Args:
            * network_id    (str):  Network identifier (e.g., "resnet-18").
        """
        # Initialize module.
        super(Network, self).__init__()

        # Define properties.
        self._id_:          str =       str(network_id)

        # Initialize logger.
        self.__logger__:    Logger =    get_logger(f"{self._id_}-network")

        # Debug initialization.
        self.__logger__.debug(f"Initialized {self}")

    # PROPERTIES ===================================================================================

    @property
    def id(self) -> str:
        """# Neural Network Identifier"""
        return self._id_

    @property
    def serial(self) -> Dict[str, Any]:
        """# Neural Network Serialization"""
        return {"id": self._id_}

    # METHODS ======================================================================================

    def load_weights(self,
        path:   Union[str, Path]
    ) -> None:
        """# Load Model Weights.

        ## Args:
            * path  (str | Path):   Path from which model weights will be loaded.
        """
        from torch  import load

        # Load weights.
        self.load_state_dict(load(Path(path), weights_only = True))

        # Debug action.
        self.__logger__.debug(f"Model weights loaded from {path}")

    def save_weights(self,
        path:   Union[str, Path]
    ) -> Path:
        """# Save Model Weights.

        ## Args:
            * path  (str | Path):   Path at which model weights will be written.

        ## Returns:
            * Path: Path at which model weights were successfuly saved.
        """
        from torch  import save

        # Resolve path.
        weights_file:   Path =  Path(path)

        # Ensure path exists.
        weights_file.parent.mkdir(parents = True, exist_ok = True)

        # Save weights.
        save(self.state_dict(), weights_file)

        # Debug action.
        self.__logger__.debug(f"Model weights saved to {weights_file}")

        # Provide path for reference.
        return weights_file

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Neural Network Object Representation"""
        return f"""<{self._id_.upper()}Network>"""