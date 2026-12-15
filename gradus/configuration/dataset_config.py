"""# gradus.configuration.dataset_config

Abstract dataset configuration & argument handling protocol.
"""

__all__ = ["DatasetConfig"]

from argparse                       import ArgumentParser
from typing                         import override

from gradus.configuration.__base__  import Config

class DatasetConfig(Config):
    """# Dataset Configuration & Argument Handler"""

    def __init__(self,
        name:   str,
        help:   str
    ):
        """# Instantiate Dataset Configuration & Argument Handler.

        ## Args:
            * name  (str):  Dataset identifier.
            * help  (str):  Description of dataset.
        """
        # Initialize configuration.
        super(DatasetConfig, self).__init__(
            parser_id =         name,
            parser_help =       help,
            subparser_title =   f"policy-id",
            subparser_help =    f"""Policy by which data will be presented during training."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Dataset Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from argparse               import _ArgumentGroup, _SubParsersAction

        from gradus.registration    import POLICY_REGISTRY

        # GENERAL ----------------------------------------------------------------------------------
        general:    _ArgumentGroup =    parser.add_argument_group(
                                            title =         "General",
                                            description =   """General dataset configuration & 
                                                              parameters."""
                                        )

        general.add_argument(
            "--root",
            dest =      "root",
            type =      str,
            default =   ".cache/data",
            help =      """Path at/from which datasets will be downloaded/loaded. Defaults to 
                        "./.cache/data/"."""
        )

        general.add_argument(
            "--batch-size",
            dest =      "batch_size",
            type =      int,
            default =   128,
            help =      """Number of samples that will be included in each batch during training. 
                        Defaults to 128."""
        )

        general.add_argument(
            "--shuffle",
            dest =      "shuffle",
            action =    "store_true",
            default =   False,
            help =      """Randomly shuffle samples on each epoch."""
        )

        general.add_argument(
            "--max-workers",
            dest =      "max_workers",
            type =      int,
            default =   0,
            help =      """Number of CPU cores to utilize for dataset processing. Defaults to 0."""
        )

        # Create sub-parser.
        subparser:  _SubParsersAction = self._create_subparser_(parser = parser)

        # Register policies.
        POLICY_REGISTRY.register_configurations(subparser = subparser)