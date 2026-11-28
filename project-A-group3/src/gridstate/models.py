"""AC and DC state and measurement models."""

from collections.abc import Callable

import numpy as np

from .case import GridCase
from .network import branch_flows, build_ybus, bus_injections


def state_from_voltage(voltage: np.ndarray, case: GridCase) -> np.ndarray:
    """Return state [non-slack voltage angles in radians, magnitudes in p.u.]."""
    keep = case.non_slack_buses - 1
    return np.r_[np.angle(voltage[keep]), np.abs(voltage)]


def voltage_from_state(state: np.ndarray, case: GridCase) -> np.ndarray:
    """Convert the AC state to complex bus voltage, with the slack angle fixed."""
    angles = np.zeros(case.bus_count)
    angles[case.non_slack_buses - 1] = state[: case.bus_count - 1]
    magnitudes = state[case.bus_count - 1 :]
    return magnitudes * np.exp(1j * angles)


def find_injection_buses(case: GridCase, tolerance_pu: float) -> np.ndarray:
    """Return 0-based buses with any specified load or generation."""
    return np.flatnonzero(
        (np.abs(case.pg) > tolerance_pu)
        | (np.abs(case.qg) > tolerance_pu)
        | (np.abs(case.pd) > tolerance_pu)
        | (np.abs(case.qd) > tolerance_pu)
    )


def find_zero_injection_buses(
    case: GridCase, injection_buses: np.ndarray
) -> np.ndarray:
    """Return zero-injection bus indices (0-based)."""
    present = np.zeros(case.bus_count, dtype=bool)
    present[injection_buses] = True
    return np.flatnonzero(~present)


def ac_measurements(
    case: GridCase,
    voltage: np.ndarray,
    injection_buses: np.ndarray,
    ybus: np.ndarray | None = None,
) -> np.ndarray:
    """Return P/Q injections, directed P/Q flows, V magnitudes and angles.

    Power and voltage magnitude are per unit; voltage angles are radians.
    """
    admittance = build_ybus(case) if ybus is None else ybus
    injections = bus_injections(case, voltage, admittance)
    flows = branch_flows(case, voltage)
    return np.r_[
        injections[injection_buses].real,
        injections[injection_buses].imag,
        flows[:, 0].real,
        flows[:, 1].real,
        flows[:, 0].imag,
        flows[:, 1].imag,
        np.abs(voltage),
        np.angle(voltage),
    ]


def dc_measurements(
    case: GridCase, angles_rad: np.ndarray, injection_buses: np.ndarray
) -> np.ndarray:
    """Return DC P injections, directed branch flows, and angle readings."""
    injections = np.zeros(case.bus_count)
    from_flows = np.zeros(case.branch_count)
    to_flows = np.zeros(case.branch_count)
    for branch, (from_bus, to_bus) in enumerate(zip(case.from_bus, case.to_bus)):
        if not case.in_service[branch]:
            continue
        flow = (angles_rad[from_bus - 1] - angles_rad[to_bus - 1]) / case.reactance[
            branch
        ]
        from_flows[branch] = flow
        to_flows[branch] = -flow
        injections[from_bus - 1] += flow
        injections[to_bus - 1] -= flow
    return np.r_[
        injections[injection_buses],
        from_flows,
        to_flows,
        angles_rad,
    ]


def dc_measurement_matrix(case: GridCase, injection_buses: np.ndarray) -> np.ndarray:
    """Build the DC measurement matrix in the same order as dc_measurements."""
    keep = case.non_slack_buses
    column_for_bus = {int(bus): index for index, bus in enumerate(keep)}
    rows = []

    for measured_bus in injection_buses:
        row = np.zeros(keep.size)
        bus_number = int(measured_bus + 1)
        for branch, (from_bus, to_bus) in enumerate(zip(case.from_bus, case.to_bus)):
            if not case.in_service[branch]:
                continue
            susceptance = 1.0 / case.reactance[branch]
            if bus_number == from_bus:
                if from_bus in column_for_bus:
                    row[column_for_bus[from_bus]] += susceptance
                if to_bus in column_for_bus:
                    row[column_for_bus[to_bus]] -= susceptance
            elif bus_number == to_bus:
                if to_bus in column_for_bus:
                    row[column_for_bus[to_bus]] += susceptance
                if from_bus in column_for_bus:
                    row[column_for_bus[from_bus]] -= susceptance
        rows.append(row)

    from_rows = []
    to_rows = []
    for branch, (from_bus, to_bus) in enumerate(zip(case.from_bus, case.to_bus)):
        row = np.zeros(keep.size)
        if case.in_service[branch]:
            susceptance = 1.0 / case.reactance[branch]
            if from_bus in column_for_bus:
                row[column_for_bus[from_bus]] += susceptance
            if to_bus in column_for_bus:
                row[column_for_bus[to_bus]] -= susceptance
        from_rows.append(row)
        to_rows.append(-row)
    rows.extend(from_rows)
    rows.extend(to_rows)

    angle_rows = np.zeros((case.bus_count, keep.size))
    for bus in keep:
        angle_rows[bus - 1, column_for_bus[int(bus)]] = 1.0
    rows.extend(angle_rows)
    return np.asarray(rows)


def numerical_jacobian(
    model: Callable[[np.ndarray], np.ndarray], state: np.ndarray, step: float
) -> np.ndarray:
    """Return central-difference sensitivities; angle step is in radians."""
    values = model(state)
    jacobian = np.empty((values.size, state.size))
    for column in range(state.size):
        delta = np.zeros_like(state)
        delta[column] = step
        jacobian[:, column] = (model(state + delta) - model(state - delta)) / (2 * step)
    return jacobian


def zero_injection_values(
    case: GridCase,
    state: np.ndarray,
    zero_buses: np.ndarray,
    ybus: np.ndarray | None = None,
) -> np.ndarray:
    """Return zero-bus active/reactive injection constraints in per unit."""
    voltage = voltage_from_state(state, case)
    injections = bus_injections(case, voltage, ybus)
    return np.r_[injections[zero_buses].real, injections[zero_buses].imag]


def dc_zero_injection_matrix(case: GridCase, zero_buses: np.ndarray) -> np.ndarray:
    """Return active-injection constraint rows for DC zero-injection buses."""
    return dc_measurement_matrix(case, zero_buses)[: zero_buses.size]
