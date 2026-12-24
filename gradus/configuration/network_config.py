"""# gradus.configuration.network_config

Abstract network configuration & argument handling protocol.
"""

__all__ = ["NetworkConfig"]

from argparse                       import ArgumentParser
from typing                         import override

from gradus.configuration.__base__  import Config

class NetworkConfig(Config):
    """# Neural Network Configuration & Argument Handler"""

    def __init__(self,
        name:   str,
        help:   str
    ):
        """# Instantiate Neural Network Configuration & Argument Handler.

        ## Args:
            * name  (str):  Network identifier.
            * help  (str):  Description of neural network.
        """
        # Initialize configuration.
        super(NetworkConfig, self).__init__(
            parser_id =         name,
            parser_help =       help,
            subparser_title =   "dataset-id",
            subparser_help =    """Dataset on which neural network will operate."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Neural Network Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        # Deferred imports.
        from argparse               import _ArgumentGroup, _SubParsersAction

        # Import dataset registry.
        from gradus.registration    import DATASET_REGISTRY

        # Declare artifcts group.
        artifacts:  _ArgumentGroup =    parser.add_argument_group(
                                            title =         "Artifacts",
                                            description =   """Model artifact management."""
                                        )

        artifacts.add_argument(
            "--weights-path",
            dest =      "weights_path",
            type =      str,
            default =   ".cache/weights",
            help =      """Path at/from which model checkpoint file will be written/retrieved."""
        )

        # Create sub-parser.
        subparser:  _SubParsersAction = self._create_subparser_(parser = parser)

        # Register datasets.
        DATASET_REGISTRY.register_configurations(subparser = subparser)