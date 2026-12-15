"""# gradus.registration.registries.rank_registry

Rank registry system implementation.
"""

__all__ = ["RankRegistry"]

from typing                                      import List, override

from pandas                                      import DataFrame

from gradus.registration.registries.__base__    import Registry
from gradus.registration.entries                import RankEntry

class RankRegistry(Registry[RankEntry]):
    """# Rank Registratino System"""

    def __init__(self):
        """# Instantiate Rank Registration System."""
        super(RankRegistry, self).__init__(id = "ranks")

    # METHODS ======================================================================================

    def sort_indices(self,
        rank_id:    str,
        dataset_id: str,
        metric:     str,
        scores:     DataFrame,
        seed:       int
    ) -> List[int]:
        """# Rank Indices Based on Metric Scores.

        ## Args:
            * rank_id       (str):          Identifier of ranking scheme being used to sort.
            * dataset_id    (str):          Identifier of dataset whose samples are being ranked.
            * metric        (str):          Metric by which samples will be ranked.
            * scores        (DataFrame):    Metric scores data sheet.
            * seed          (int):          Random number generation seed.

        ## Returns:
            * List[int]:    Indices sorted by order of metric + ranking scheme.
        """
        return  self.get_entry(entry_id = rank_id).cls(
                    dataset_id =    dataset_id,
                    scores =        scores,
                    metric =        metric,
                    seed =          seed
                ).indices

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> RankEntry:
        """# Create Rank Entry.

        ## Returns:
            * RankEntry:    New rank entry instance.
        """
        return RankEntry(**kwargs)