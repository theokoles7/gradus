"""# gradus.commands.score_dataset.args

Argument definitions & parsing for `score-dataset` command.
"""

__all__ = ["ScoreDatasetConfig"]

from argparse               import ArgumentParser
from typing                 import override

from gradus.configuration   import CommandConfig

class ScoreDatasetConfig(CommandConfig):
    """# Dataset Scoring Command Configuration"""

    def __init__(self):
        """# Instantiate Dataset Scoring Command Configuration."""
        # Initialize configuration.
        super(ScoreDatasetConfig, self).__init__(
            name =              "score-dataset",
            help =              """Compute & cache per-sample metric scores for a dataset.""",
            subparser_title =   "dataset-id",
            subparser_help =    """Identifier of dataset being scored."""
        )

    # HELPERS ======================================================================================

    @override
    def _define_arguments_(self,
        parser: ArgumentParser
    ) -> None:
        """# Define Dataset Scoring Arguments.

        ## Args:
            * parser    (ArgumentParser):   Parser to whom arguments will be attributed.
        """
        from gradus.registration    import DATASET_REGISTRY, METRIC_REGISTRY

        parser.add_argument(
            "dataset_id",
            type =      str,
            choices =   DATASET_REGISTRY.list_entries(),
            help =      """Identifier of dataset being scored."""
        )

        parser.add_argument(
            "--metrics",
            dest =      "metrics",
            type =      str,
            nargs =     "+",
            choices =   METRIC_REGISTRY.list_entries() + ["all"],
            default =   ["all"],
            help =      """Metric(s) to compute. Defaults to all registered metrics."""
        )

        parser.add_argument(
            "--output-path",
            dest =      "output_path",
            type =      str,
            default =   ".cache/scores",
            help =      """Path at which dataset scores will be written. Defaults to 
                        "./.cache/scores/"."""
        )

        parser.add_argument(
            "--seed",
            dest =      "seed",
            type =      int,
            default =   1,
            help =      """Random number generation seed. Defaults to 1."""
        )