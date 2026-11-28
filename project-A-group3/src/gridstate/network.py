"""AC admittance matrix, bus injections and branch-end power flows."""

import numpy as np

from .case import GridCase


def build_ybus(case: GridCase) -> np.ndarray:
    """Build the complex bus admittance matrix, including taps and charging."""
    ybus = np.zeros((case.bus_count, case.bus_count), dtype=complex)
    for branch in range(case.branch_count):
        if not case.in_service[branch]:
            continue

        resistance = case.resistance[branch]
        reactance = case.reactance[branch]
        series_admittance = 1.0 / complex(resistance, reactance)
        tap = case.tap[branch] if case.tap[branch] != 0 else 1.0
        complex_tap = tap * np.exp(1j * case.phase_shift_rad[branch])
        from_index = case.from_bus[branch] - 1
        to_index = case.to_bus[branch] - 1
        shunt = 1j * case.charging[branch] / 2

        ybus[from_index, from_index] += (series_admittance + shunt) / abs(
            complex_tap
        ) ** 2
        ybus[from_index, to_index] -= series_admittance / np.conj(complex_tap)
        ybus[to_index, from_index] -= series_admittance / complex_tap
        ybus[to_index, to_index] += series_admittance + shunt
    return ybus


def bus_injections(
    case: GridCase, voltage: np.ndarray, ybus: np.ndarray | None = None
) -> np.ndarray:
    """Return complex net bus injections S=V*conj(YV), in per unit."""
    admittance = build_ybus(case) if ybus is None else ybus
    return voltage * np.conj(admittance @ voltage)


def branch_flows(case: GridCase, voltage: np.ndarray) -> np.ndarray:
    """Return complex branch-end powers [from, to], in per unit."""
    flows = np.zeros((case.branch_count, 2), dtype=complex)
    for branch in range(case.branch_count):
        if not case.in_service[branch]:
            continue

        series_admittance = 1.0 / complex(
            case.resistance[branch],
            case.reactance[branch],
        )
        tap = case.tap[branch] if case.tap[branch] != 0 else 1.0
        complex_tap = tap * np.exp(1j * case.phase_shift_rad[branch])
        from_index = case.from_bus[branch] - 1
        to_index = case.to_bus[branch] - 1
        from_voltage = voltage[from_index]
        to_voltage = voltage[to_index]
        shunt = 1j * case.charging[branch] / 2

        from_current = (series_admittance + shunt) * from_voltage / abs(
            complex_tap
        ) ** 2 - series_admittance * to_voltage / np.conj(complex_tap)
        to_current = (
            series_admittance + shunt
        ) * to_voltage - series_admittance * from_voltage / complex_tap
        flows[branch, 0] = from_voltage * np.conj(from_current)
        flows[branch, 1] = to_voltage * np.conj(to_current)
    return flows
