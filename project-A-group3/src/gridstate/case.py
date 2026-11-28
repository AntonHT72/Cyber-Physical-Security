"""MATPOWER case loading and the IEEE 57-bus data structure."""

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .config import CASE_FILE


@dataclass(frozen=True)
class GridCase:
    """Network data in per unit, with MATPOWER bus numbers kept 1-based."""

    base_mva: float
    bus_type: np.ndarray
    pg: np.ndarray
    qg: np.ndarray
    pd: np.ndarray
    qd: np.ndarray
    vm: np.ndarray
    va_rad: np.ndarray
    from_bus: np.ndarray
    to_bus: np.ndarray
    resistance: np.ndarray
    reactance: np.ndarray
    charging: np.ndarray
    tap: np.ndarray
    phase_shift_rad: np.ndarray
    in_service: np.ndarray

    @property
    def bus_count(self) -> int:
        """Return the number of buses in the case."""
        return int(self.bus_type.size)

    @property
    def branch_count(self) -> int:
        """Return the number of branch records, including out-of-service lines."""
        return int(self.from_bus.size)

    @property
    def slack_bus(self) -> int:
        """Return the reference bus number using MATPOWER's 1-based indexing."""
        slack = np.flatnonzero(self.bus_type == 3)
        if slack.size != 1:
            raise ValueError("case must contain exactly one reference bus")
        return int(slack[0] + 1)

    @property
    def non_slack_buses(self) -> np.ndarray:
        """Return non-reference bus numbers using 1-based indexing."""
        return np.asarray(
            [bus for bus in range(1, self.bus_count + 1) if bus != self.slack_bus],
            dtype=int,
        )


def _read_matpower_table(text: str, table_name: str) -> np.ndarray:
    """Parse a numeric MATPOWER table, ignoring trailing percent comments."""
    match = re.search(
        rf"mpc\.{re.escape(table_name)}\s*=\s*\[(.*?)\];",
        text,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError(f"case file does not define mpc.{table_name}")

    rows = []
    for source_line in match.group(1).splitlines():
        line = source_line.split("%", maxsplit=1)[0].strip()
        if line:
            fields = re.split(r"[\s,]+", line.rstrip(";"))
            rows.append([float(field) for field in fields])
    if not rows:
        raise ValueError(f"MATPOWER table {table_name} is empty")
    return np.asarray(rows, dtype=float)


def load_case(path: Path = CASE_FILE) -> GridCase:
    """Load MATPOWER bus, generator and branch records; powers are returned in p.u."""
    case_path = Path(path)
    if not case_path.is_file():
        raise FileNotFoundError(f"IEEE 57-bus case file not found: {case_path}")

    text = case_path.read_text(encoding="utf-8")
    base_match = re.search(
        r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)",
        text,
    )
    if base_match is None:
        raise ValueError("case file does not define mpc.baseMVA")

    base_mva = float(base_match.group(1))
    bus = _read_matpower_table(text, "bus")
    generator = _read_matpower_table(text, "gen")
    branch = _read_matpower_table(text, "branch")

    bus_count = bus.shape[0]
    expected_numbers = np.arange(1, bus_count + 1)
    if not np.array_equal(bus[:, 0], expected_numbers):
        raise ValueError("bus numbers must be consecutive and start at bus 1")
    if branch.shape[1] < 11 or generator.shape[1] < 8:
        raise ValueError("case file is missing required MATPOWER columns")

    pg = np.zeros(bus_count)
    qg = np.zeros(bus_count)
    for row in generator[generator[:, 7] > 0]:
        bus_index = int(row[0]) - 1
        pg[bus_index] += row[1] / base_mva
        qg[bus_index] += row[2] / base_mva

    return GridCase(
        base_mva=base_mva,
        bus_type=bus[:, 1].astype(int),
        pg=pg,
        qg=qg,
        pd=bus[:, 2] / base_mva,
        qd=bus[:, 3] / base_mva,
        vm=bus[:, 7],
        va_rad=np.radians(bus[:, 8]),
        from_bus=branch[:, 0].astype(int),
        to_bus=branch[:, 1].astype(int),
        resistance=branch[:, 2],
        reactance=branch[:, 3],
        charging=branch[:, 4],
        tap=branch[:, 8],
        phase_shift_rad=np.radians(branch[:, 9]),
        in_service=branch[:, 10].astype(bool),
    )
