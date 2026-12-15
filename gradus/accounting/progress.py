"""# gradus.accounting.progress

Training progress report implementation.
"""

__all__ = ["Progress"]

from typing import Dict

class Progress():
    """# Training Progress Snapshot"""

    def __init__(self,
        epochs:     int =   0,
        updates:    int =   0,
        samples:    int =   0
    ):
        """# Instantiate Training Progress.

        ## Args:
            * epochs    (int):  Number of completed training epochs. Defaults to 0.
            * updates   (int):  Number of completed optimizer updates. Defaults to 0.
            * samples   (int):  Number of processed training sample presentations. Defaults to 0.
        """
        # Validate counters.
        for name, value in {"epochs": epochs, "updates": updates, "samples": samples}.items():

            # If counter is not a non-negative integer...
            if type(value) is not int or value < 0:

                # Report error.
                raise ValueError(f"""Progress counter "{name}" must be a non-negative integer""")

        # Define properties.
        self._epochs_:  int =   epochs
        self._updates_: int =   updates
        self._samples_: int =   samples

    # PROPERTIES ===================================================================================

    @property
    def epochs(self,) -> int:
        """# Completed Training Epochs"""
        return self._epochs_

    @property
    def samples(self) -> int:
        """# Processed Training Sample Presentations"""
        return self._samples_

    @property
    def serial(self) -> Dict[str, int]:
        """# Training Progress Serialization"""
        return  {
                    "epochs":   self._epochs_,
                    "samples":  self._samples_,
                    "updates":  self._updates_
                }

    @property
    def updates(self) -> int:
        """# Completed Optimizer Updates"""
        return self._updates_

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Training Progress Object Representation"""
        return  (
                    f"<Progress("
                    f"epochs = {self._epochs_}, "
                    f"samples = {self._samples_}, "
                    f"updates = {self._updates_}"
                    ")>"
                )