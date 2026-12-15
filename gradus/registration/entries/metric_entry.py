"""# gradus.registration.entries.metric_entry

Metric registration entry implementation.
"""

__all__ = ["MetricEntry"]

from typing                                 import List, Optional, Type, TYPE_CHECKING

from gradus.configuration                   import MetricConfig
from gradus.registration.entries.__base__   import Entry

if TYPE_CHECKING: from gradus.metrics       import MetricT

class MetricEntry(Entry):
    """# Metric Registration Entry"""

    def __init__(self,
        id:     str,
        cls:    "MetricT",
        config: Type[MetricConfig],
        tags:   Optional[List[str]]
    ):
        """# Instantiate Metric Registration Entry.

        ## Args:
            * id        (str):                  Metric identifier.
            * cls       (MetricT):              Metric class.
            * config    (Type[MetricConfig]):   Metric configuration & argument handler class.
            * tags      (List[str] | None):     Taxonomical descriptors/key words.
        """
        # Initialize entry.
        super(MetricEntry, self).__init__(
            id =        id,
            config =    config,
            tags =      tags
        )

        # Define properties.
        self._cls_: "MetricT" =   cls

    # PROPERTIES ===================================================================================

    @property
    def cls(self) -> "MetricT":
        """# Metric Class"""
        return self._cls_