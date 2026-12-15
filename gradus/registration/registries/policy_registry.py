"""# gradus.registration.registries.policy_registry

Data policy registry system implementation.
"""

__all__ = ["PolicyRegistry"]

from typing                                     import override, TYPE_CHECKING

from gradus.registration.entries                import PolicyEntry
from gradus.registration.registries.__base__    import Registry

if TYPE_CHECKING: from gradus.policies          import PolicyT

class PolicyRegistry(Registry[PolicyEntry]):
    """# Data Policy Registration System"""

    def __init__(self,):
        """# Instantiate Data Policy Registration System."""
        super(PolicyRegistry, self).__init__(id = "policies")

    # METHODS ======================================================================================

    def load_policy(self,
        policy_id:  str,
        *args,
        **kwargs
    ) -> "PolicyT":
        """# Load & Instantiate Registered Data Policy.

        ## Args:
            * policy_id (str):  Identifier of data policy being loaded.

        ## Returns:
            * PolicyT:  Data policy instantiated with provided arguments.
        """
        return self.get_entry(entry_id = policy_id).cls(*args, **kwargs)

    # HELPERS ======================================================================================

    @override
    def _create_entry_(self, **kwargs) -> PolicyEntry:
        """# Create Data Policy Entry.

        ## Returns:
            * PolicyEntry:  New data policy entry instance.
        """
        return PolicyEntry(**kwargs)