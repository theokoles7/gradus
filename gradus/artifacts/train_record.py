"""# gradus.artifacts.train_record

Training run record implementation.
"""

__all__ = ["TrainRecord"]

from functools              import cached_property
from pathlib                import Path
from typing                 import Any, Dict, List, Union

from torch                  import device as t_device

from gradus.telemetry       import Observation

class TrainRecord():
    """# Training Run Record"""

    def __init__(self,
        network_config: Dict[str, Any],
        dataset_config: Dict[str, Any],
        epochs:         int,
        device:         t_device,
        seed:           int,
        output_path:    Union[str, Path] =  "results",
        cache_path:     Union[str, Path] =  ".cache"
    ):
        """# Instantiate Training Run Record.

        ## Args:
            * network_config    (Dict[str, Any]):   Network configuration map.
            * dataset_config    (Dict[str, Any]):   Dataset configuration map.
            * epochs            (int):              Number of epochs this run will train for.
            * device            (device):           Device used for this run.
            * seed              (int):              Random seed used for this run.
            * output_path       (str | Path):       Path at which run records will be written.
                                                    Defaults to "./results/".
            * cache_path        (str | Path):       Path at which run artifacts will be cached.
                                                    Defaults to "./.cache/".
        """
        # Define properties.
        self._network_config_:  Dict[str, Any] =    network_config
        self._dataset_config_:  Dict[str, Any] =    dataset_config
        self._epochs_:          int =               epochs
        self._device_:          t_device =          device
        self._seed_:            int =               seed
        self._observations_:    List[Observation] = []

        # Resolve & ensure paths exist.
        self._output_path_:     Path =              Path(output_path)
        self._output_path_.mkdir(parents = True, exist_ok = True)

        self._cache_path_:      Path =              Path(cache_path)
        self._cache_path_.mkdir(parents = True, exist_ok = True)

    # PROPERTIES ===================================================================================

    @property
    def already_exists(self) -> bool:
        """# Run Already Recorded?"""
        # Check for existing record file at this run's hash.
        return self.record_path.exists()

    @property
    def config(self) -> Dict[str, Any]:
        """# Run Configuration

        Identity-defining configuration only - everything that contributes to this run's hash.
        Incidental execution details (e.g. device) are recorded separately, not hashed.
        """
        return  {
                    "network": self._network_config_,
                    "dataset": self._dataset_config_,
                    "seed":     self._seed_,
                    "epochs":   self._epochs_
                }

    @cached_property
    def hash(self) -> str:
        """# Unique Run Hash"""
        from hashlib    import md5
        from json       import dumps

        # Hash the run's identifying configuration.
        return md5(dumps(self.config, sort_keys = True).encode()).hexdigest()

    @property
    def record_path(self) -> Path:
        """# Path at Which This Run's Record Will Be Written"""
        return  (
                    self._output_path_                                                 /
                    f"""{self._network_config_["id"]}_{self._dataset_config_["id"]}""" /
                    f"{self.hash}.json"
                )

    @property
    def summary(self) -> Dict[str, Any]:
        """# Computed Run Summary"""
        # Pull final/best values from the recorded observation stream.
        val_accuracies: List[float] =   self._values_(signal_id = "val_accuracy")
        val_losses:     List[float] =   self._values_(signal_id = "val_loss")

        # If no validation accuracy was ever recorded, no summary is derivable yet.
        if not val_accuracies:  return {}

        # Resolve best epoch by highest validation accuracy.
        best_index:     int =           val_accuracies.index(max(val_accuracies))

        return  {
                    "final_val_accuracy": val_accuracies[-1],
                    "final_val_loss":     val_losses[-1],
                    "best_val_accuracy":  val_accuracies[best_index],
                    "best_epoch":         best_index + 1
                }

    @property
    def weights_path(self) -> Path:
        """# Path at Which Network Weights Will Be Stored"""
        return self._cache_path_ / "weights" / f"{self.hash}.pth"

    # METHODS ======================================================================================

    def record(self,
        observations: List[Observation]
    ) -> None:
        """# Record Observations.

        ## Args:
            * observations  (List[Observation]):    Observations to append to this run's record.
        """
        # Extend recorded observation stream.
        self._observations_.extend(observations)

    def save(self) -> None:
        """# Save Run Record."""
        from json import dump

        # Ensure record's parent directory exists.
        self.record_path.parent.mkdir(parents = True, exist_ok = True)

        # Write record.
        with open(self.record_path, "w") as record_file:

            dump(
                {
                    "config":       self.config,
                    "device":       str(self._device_),
                    "summary":      self.summary,
                    "observations": [o.serial for o in self._observations_]
                },
                record_file,
                indent  = 2,
                default = str
            )

    # HELPERS ======================================================================================

    def _values_(self,
        signal_id:  str
    ) -> List[Any]:
        """# Extract Values for a Given Signal, in Recorded Order.

        ## Args:
            * signal_id (str):  Identifier of signal whose values are being extracted.

        ## Returns:
            * List[Any]:    Recorded values for this signal.
        """
        return [o.value for o in self._observations_ if o.signal.id == signal_id]