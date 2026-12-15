"""# gradus.commands.score_dataset.main

Main process entry point for `score-dataset` command.
"""

__all__ = ["score_dataset_entry_point"]

from pathlib                                import Path
from typing                                 import Any, Dict, List, Set, Union

from gradus.commands.score_dataset.__args__ import ScoreDatasetConfig
from gradus.registration                    import register_command

@register_command(
    id =        "score-dataset",
    config =    ScoreDatasetConfig
)
def score_dataset_entry_point(
    dataset_id:     str,
    metrics:        List[str] =         ["all"],
    output_path:    Union[str, Path] =  ".cache/scores",
    seed:           int =               1,
    *args,
    **kwargs
) -> Path:
    """# Compute & Cache Per-Sample Metric Scores for a Dataset.

    ## Args:
        * dataset_id    (str):          Identifier of dataset being scored.
        * metrics       (List[str]):    Metric(s) to compute. Defaults to all registered metrics.
        * output_path   (str | Path):   Path at which dataset scores will be written. Defaults to 
                                        "./.cache/scores/".
        * seed          (int):          Random number generation seed. Defaults to 1.

    ## Returns:
        * Path: Path at which scores were saved.
    """
    from logging                import Logger

    from torch                  import Tensor
    from tqdm                   import tqdm

    from gradus.artifacts       import DatasetMetrics
    from gradus.datasets        import Dataset
    from gradus.registration    import DATASET_REGISTRY, METRIC_REGISTRY
    from gradus.utilities       import get_logger, set_seed

    # Set seed.
    set_seed(seed = seed)

    # Initialize logger.
    logger:     Logger =            get_logger("dataset-scoring")

    # Load dataset.
    dataset:    Dataset =           DATASET_REGISTRY.load_dataset(dataset_id, epochs = 1, **kwargs)

    # Resolve which metrics to compute.
    scheduled:  List[str] =         METRIC_REGISTRY.list_entries() if "all" in metrics else metrics

    # Load, or initialize, dataset metrics.
    scores:     DatasetMetrics =    DatasetMetrics(
                                        dataset_id =    dataset_id,
                                        num_samples =   len(dataset.train_data),
                                        seed =          seed,
                                        scores_path =   output_path
                                    )

    # Determine unscored sample indices per metric.
    unscored:   Dict[str, Set[int]] = {metric: scores.get_unscored(metric) for metric in scheduled}

    # If anything remains unscored...
    if any(unscored.values()):

        # Log process initiation.
        logger.info(f"Scoring {dataset_id} ({len(dataset.train_data)} samples; metrics: {scheduled})")

        # For each sample...
        for i in tqdm(range(len(dataset.train_data)), desc = f"Scoring {dataset_id}", unit = "sample"):

            # Determine which metrics still need computing for this sample.
            to_compute: List[str] = [metric for metric in scheduled if i in unscored[metric]]

            # If nothing to compute for this sample, move on.
            if not to_compute: continue

            # Unpack sample & label.
            sample: Tensor = dataset.train_data[i][0]
            label:  Any    = dataset.train_data[i][1]

            # Compute each outstanding metric for this sample.
            row: Dict[str, Any] = {}

            # For each metric that needs computing...
            for metric_id in to_compute:

                # Compute metric, recording NaN & warning on failure for continuity.
                try:    row[metric_id] = METRIC_REGISTRY.compute(metric_id, sample)
                except Exception as e:
                    row[metric_id] = float("nan")
                    logger.warning(f"Metric '{metric_id}' failed for sample {i}: {e}")

            # Record row.
            scores.record_row(index = i, label = dataset.classes[label], scores = row)

    # Save scores.
    path:       Path =              scores.save()

    # Communicate scores location.
    logger.info(f"Scores saved to {path}")

    # Provide scores path.
    return path