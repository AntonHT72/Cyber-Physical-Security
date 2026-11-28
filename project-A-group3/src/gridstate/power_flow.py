"""AC power-flow solution for the IEEE 57-bus case."""

import numpy as np
from scipy.optimize import root

from .case import GridCase
from .config import POWER_FLOW_TOL_PU
from .network import build_ybus


def solve_power_flow(case: GridCase) -> np.ndarray:
    """Solve AC power flow and return complex bus voltage in p.u."""
    ybus = build_ybus(case)
    slack_index = case.slack_bus - 1
    angle_indices = np.asarray(
        [index for index in range(case.bus_count) if index != slack_index]
    )
    pq_indices = np.flatnonzero(case.bus_type == 1)
    specified_p = case.pg - case.pd
    specified_q = case.qg - case.qd

    def voltage_from_power_flow_state(state: np.ndarray) -> np.ndarray:
        """Map free angles in radians and PQ magnitudes in p.u. to voltage."""
        angles = np.zeros(case.bus_count)
        angles[slack_index] = case.va_rad[slack_index]
        angles[angle_indices] = state[: angle_indices.size]
        magnitudes = case.vm.copy()
        magnitudes[pq_indices] = state[angle_indices.size :]
        return magnitudes * np.exp(1j * angles)

    def mismatch(state: np.ndarray) -> np.ndarray:
        """Return active/reactive power mismatches in per unit."""
        voltage = voltage_from_power_flow_state(state)
        calculated = voltage * np.conj(ybus @ voltage)
        active_mismatch = (calculated.real - specified_p)[angle_indices]
        reactive_mismatch = (calculated.imag - specified_q)[pq_indices]
        return np.r_[active_mismatch, reactive_mismatch]

    initial_state = np.r_[case.va_rad[angle_indices], case.vm[pq_indices]]
    result = root(mismatch, initial_state, method="hybr", tol=1e-10)
    residual_norm = float(np.linalg.norm(mismatch(result.x), ord=np.inf))
    if not result.success or residual_norm > POWER_FLOW_TOL_PU:
        raise RuntimeError(
            "AC power flow did not converge: "
            f"{result.message}; residual infinity norm={residual_norm:.3e} p.u."
        )
    return voltage_from_power_flow_state(result.x)
