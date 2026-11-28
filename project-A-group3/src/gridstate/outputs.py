"""Small output helpers shared by numbered experiment scripts."""

import csv
from pathlib import Path
from typing import Any


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    """Write one CSV result, creating its parent directory when required."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a project CSV result as dictionaries keyed by column name."""
    with Path(path).open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
