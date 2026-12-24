"""# gradus.telemetry.observation

Observed signal value implementation.
"""

__all__ = ["Observation"]

from typing                     import Any, Dict

from gradus.telemetry.signal    import Signal

class Observation():
    """# Observed Signal Value"""

    def __init__(self,
        signal: Signal,
        value:  Any,
        step:   int
    ):
        """# Instantiate Observation.

        ## Args:
            * signal    (Signal):   Identity of the observed value.
            * value     (Any):      Observed value.
            * step      (int):      Point in training progress at which this value was observed.
        """
        # Define properties.
        self._signal_:  Signal =    signal
        self._value_:   Any =       value
        self._step_:    int =       step

    # PROPERTIES ===================================================================================

    @property
    def serial(self) -> Dict[str, Any]:
        """# Observation Serialization"""
        return  {
                    "signal":   self._signal_.serial,
                    "value":    self._value_,
                    "step":     self._step_
                }

    @property
    def signal(self) -> Signal:
        """# Observed Signal Identity"""
        return self._signal_

    @property
    def step(self) -> int:
        """# Observation Step"""
        return self._step_

    @property
    def value(self) -> Any:
        """# Observation Value"""
        return self._value_

    # DUNDERS ======================================================================================

    def __repr__(self) -> str:
        """# Observation Object Representation"""
        return  (
                    f"<Observation("
                    f"signal = {self._signal_}, "
                    f"value = {self._value_}, "
                    f"step = {self._step_}"
                    f")>"
                )