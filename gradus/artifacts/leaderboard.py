"""# gradus.artifacts.leaderboard

Derived run leaderboard implementation.
"""

__all__ = ["build_leaderboard"]

from csv        import DictWriter
from json       import load
from pathlib    import Path
from typing     import Any, Dict, List, Set, Union

def build_leaderboard(
    results_path:   Union[str, Path] =  "results"
) -> Path:
    """# Rebuild Leaderboard from Authoritative Run Records.

    ## Args:
        * results_path  (str | Path):   Path under which run records are written. Defaults to 
                                        "results".

    ## Returns:
        * Path: Path at which the rebuilt leaderboard was written.
    """
    # Resolve results directory.
    directory:          Path =                  Path(results_path)

    # Collect a flat row per discovered run record.
    rows:               List[Dict[str, Any]] =  []

    # For each run record discovered...
    for record_file in sorted(directory.glob("*/*.json")):

        # Load record.
        with open(record_file, "r") as file: record: Dict[str, Any] = load(file)

        # Flatten config + summary into one comparison row.
        rows.append({
            "network":  record["config"]["network"]["id"],
            **_flatten_(prefix = "network", value = record["config"]["network"], skip = {"id"}),
            "dataset":  record["config"]["dataset"]["id"],
            **_flatten_(prefix = "dataset", value = record["config"]["dataset"], skip = {"id"}),
            "seed":     record["config"]["seed"],
            "epochs":   record["config"]["epochs"],
            "hash":     record_file.stem,
            **record["summary"]
        })

    # Resolve leaderboard path.
    leaderboard_path:   Path =                  directory / "leaderboard.csv"

    # If no records were discovered, nothing to write.
    if not rows: return leaderboard_path

    # Resolve full set of columns across all rows, preserving first-seen order.
    columns:            List[str] =             []

    # For each row discovered...
    for row in rows:

        # For each column in this row...
        for column in row:

            # Track new column, if column has not yet been seen...
            if column not in columns: columns.append(column)

    # Open file for writing...
    with open(leaderboard_path, "w", newline = "") as file:

        # Initialize dictionary writer.
        writer: DictWriter = DictWriter(file, fieldnames = columns, restval = "")

        # Write header & rows.
        writer.writeheader(); writer.writerows(rows)

    # Provide leaderboard path.
    return leaderboard_path

# HELPERS ==========================================================================================

def _flatten_(
    prefix: str,
    value:  Any,
    skip:   Set[str] = set()
) -> Dict[str, Any]:
    """# Flatten a Nested Configuration Value into Dotted Columns.

    Recurses through arbitrarily-nested configuration dicts (e.g. a policy wrapping a schedule),
    producing one flat `prefix_key` column per leaf value.

    ## Args:
        * prefix    (str):          Column name prefix accumulated so far.
        * value     (Any):          Value being flattened. Recurses if this is a dict.
        * skip      (Set[str]):     Keys to omit at this level (e.g. "id", already its own column).

    ## Returns:
        * Dict[str, Any]:   Flattened `{column: value}` pairs.
    """
    # If value is not a dict, it's a leaf - expose it under its accumulated column name.
    if not isinstance(value, dict): return {prefix: value}

    # Otherwise, recurse into each key, accumulating the column name as we go.
    flattened:  Dict[str, Any] = {}

    for key, nested_value in value.items():

        # Skip keys explicitly excluded at this level.
        if key in skip: continue

        flattened.update(_flatten_(prefix = f"{prefix}_{key}", value = nested_value))

    return flattened