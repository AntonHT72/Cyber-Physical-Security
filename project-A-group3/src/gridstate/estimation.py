"""Constrained AC/DC weighted-least-squares estimators and residual metrics."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.linalg import null_space

from .case import GridCase
from .config import AC_UPDATE_TOL, JACOBIAN_STEP, MAX_AC_ITERATIONS
from .models import (
    numerical_jacobian,
    voltage_from_state,
    zero_injection_values,
)
from .network import build_ybus


@dataclass(frozen=True)
class Estimate:
    """Estimator output; residual norm is in the measurement's native units."""

    state: np.ndarray
    iterations: int
    update_norm: float
    residual_norm: float


class EstimationError(RuntimeError):
    """Raised when an estimator cannot return a converged state."""


def estimate_ac(
    case: GridCase,
    measurements: np.ndarray,
    initial_state: np.ndarray,
    injection_buses: np.ndarray,
    zero_buses: np.ndarray,
    sigma_pu: float,
) -> Estimate:
    """Estimate AC angles (rad) and voltage magnitudes (p.u.) with WLS.

    The active/reactive injection constraints at zero-injection buses are
    enforced by a KKT update. Measurement and constraint powers are in p.u.
    """
    from .models import ac_measurements

    admittance = build_ybus(case)

    def measurement_model(state: np.ndarray) -> np.ndarray:
        """Evaluate predicted measurements for angles in rad and V in p.u."""
        voltage = voltage_from_state(state, case)
        return ac_measurements(case, voltage, injection_buses, ybus=admittance)

    def constraints(state: np.ndarray) -> np.ndarray:
        """Evaluate zero-bus active/reactive injection constraints in p.u."""
        return zero_injection_values(case, state, zero_buses, ybus=admittance)

    state = initial_state.copy()
    update_norm = float("inf")
    residual_norm = float("inf")

    for iteration in range(1, MAX_AC_ITERATIONS + 1):
        prediction = measurement_model(state)
        residual = measurements - prediction
        jacobian = numerical_jacobian(measurement_model, state, JACOBIAN_STEP)
        constraint_values = constraints(state)
        constraint_jacobian = numerical_jacobian(constraints, state, JACOBIAN_STEP)

        gain = jacobian.T @ jacobian / sigma_pu**2
        right_side = jacobian.T @ residual / sigma_pu**2
        if constraint_jacobian.size:
            count = constraint_values.size
            kkt = np.block(
                [
                    [gain, constraint_jacobian.T],
                    [constraint_jacobian, np.zeros((count, count))],
                ]
            )
            solution = np.linalg.solve(kkt, np.r_[right_side, -constraint_values])
            delta = solution[: state.size]
        else:
            delta = np.linalg.solve(gain, right_side)

        state += delta
        update_norm = float(np.linalg.norm(delta, ord=np.inf))
        residual_norm = float(np.linalg.norm(measurements - measurement_model(state)))
        if update_norm < AC_UPDATE_TOL:
            return Estimate(
                state=state,
                iterations=iteration,
                update_norm=update_norm,
                residual_norm=residual_norm,
            )

    raise EstimationError(
        "constrained AC WLS did not converge after "
        f"{MAX_AC_ITERATIONS} iterations; update infinity norm="
        f"{update_norm:.3e}, measurement residual norm={residual_norm:.3e}"
    )


def estimate_dc(
    measurement_matrix: np.ndarray,
    measurements: np.ndarray,
    constraint_matrix: np.ndarray,
    sigma_pu: float,
) -> Estimate:
    """Estimate non-slack voltage angles (rad) by constrained linear WLS."""
    weight = 1.0 / sigma_pu**2
    gain = measurement_matrix.T @ measurement_matrix * weight
    right_side = measurement_matrix.T @ measurements * weight
    if constraint_matrix.size:
        count = constraint_matrix.shape[0]
        kkt = np.block(
            [
                [gain, constraint_matrix.T],
                [constraint_matrix, np.zeros((count, count))],
            ]
        )
        state = np.linalg.solve(kkt, np.r_[right_side, np.zeros(count)])[
            : measurement_matrix.shape[1]
        ]
    else:
        state = np.linalg.solve(gain, right_side)

    residual = measurements - measurement_matrix @ state
    return Estimate(
        state=state,
        iterations=1,
        update_norm=0.0,
        residual_norm=float(np.linalg.norm(residual)),
    )


def residual_statistics(
    measurements: np.ndarray,
    predicted: np.ndarray,
    jacobian: np.ndarray,
    sigma_pu: float,
    constraint_jacobian: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return chi-square statistic and largest normalized residual.

    The first value is dimensionless J; the second is a dimensionless
    measurement-wise normalized residual.
    """
    residual = measurements - predicted
    if constraint_jacobian is not None and constraint_jacobian.size:
        free_states = null_space(constraint_jacobian)
        tangent = jacobian @ free_states
    else:
        tangent = jacobian

    projection = tangent @ np.linalg.solve(tangent.T @ tangent, tangent.T)
    residual_variance = sigma_pu**2 * np.maximum(
        1.0 - np.sum(projection**2, axis=1),
        1e-14,
    )
    normalized_residual = np.abs(residual) / np.sqrt(residual_variance)
    statistic = float(residual @ residual / sigma_pu**2)
    return statistic, float(np.max(normalized_residual))


def residual_degrees_of_freedom(
    measurement_count: int,
    state_count: int,
    constraint_jacobian: np.ndarray,
) -> int:
    """Return residual dimension after accounting for independent constraints."""
    constraint_rank = int(np.linalg.matrix_rank(constraint_jacobian))
    return measurement_count - (state_count - constraint_rank)
