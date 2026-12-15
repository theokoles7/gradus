"""# gradus.telemetry.signal

Training signal protocol.
"""

__all__ = ["Signal"]

from typing                     import Any, Dict

from gradus.accounting.clock    import Clock

class Signal():
    """# Observable Training Signal"""

    def __init__(self,
        id:     str,
        unit:   Clock
    ):
        """# Instantiate Signal.

        ## Args:
            * id    (str):      Observed signal name/identifier.
            * unit  (Clock):    Unit at which the signal is measured.
        """
        # Define properties.
        self._id_:      str =   str(id)
        self._unit_:    Clock = Clock(unit)

    # PROPERTIES ===================================================================================

    @property
    def id(self) -> str:
        """# Signal Name/Identifier"""
        return self._id_

    @property
    def serial(self) -> Dict[str, Any]:
        """# Signal Serialization"""
        return {"id": self._id_, "unit": self._unit_}

    @property
    def unit(self) -> Clock:
        """# Measurement Unit"""
        return self._unit_

    # DUNDERS ======================================================================================

    def __eq__(self,
        other:  Any
    ) -> bool:
        """# Signal Equality"""
        return isinstance(other, Signal) and (self._id_, self._unit_) == (other._id_, other._unit_)

    def __hash__(self) -> int:
        """# Signal Hash"""
        return hash((self._id_, self._unit_))

    def __repr__(self) -> str:
        """# Signal Object Representation"""
        return f"""<Signal(id = {self._id_}, unit = {self._unit_})>"""