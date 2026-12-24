"""# gradus.curricula.scope

Curriculum ranking scop type definitions.
"""

__all__ = ["Scope"]

from enum   import StrEnum

class Scope(StrEnum):
    """# Curriculum Ranking Scope"""

    SAMPLE_WISE =   "sample-wise"
    BATCH_WISE =    "batch-wise"