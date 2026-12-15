"""# gradus.artifacts.leaderboard

Derived run leaderboard implementation.
"""

__all__ = ["build_leaderboard"]

from csv        import DictWriter
from json       import load
from pathlib    import Path
from typing     import Any, Dict, List, Union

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
            **{f"network_{k}": v for k, v in record["config"]["network"].items() if k != "id"},
            "dataset":  record["config"]["dataset"]["id"],
            **{f"dataset_{k}": v for k, v in record["config"]["dataset"].items() if k != "id"},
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