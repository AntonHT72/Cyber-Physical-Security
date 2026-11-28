"""Measurement attack constructions used in the isolated simulation."""

from collections.abc import Callable

import numpy as np
from scipy.linalg import null_space

from .case import GridCase


def project_direction_into_constraints(
    direction: np.ndarray,
    constraint_matrix: np.ndarray,
) -> np.ndarray:
    """Project and normalize a state direction satisfying linear constraints."""
    if constraint_matrix.size:
        allowed_directions = null_space(constraint_matrix)
        projected = allowed_directions @ (allowed_directions.T @ direction)
    else:
        projected = direction.copy()
    norm = float(np.linalg.norm(projected))
    if norm <= 1e-14:
        raise ValueError("requested direction is incompatible with constraints")
    return projected / norm


def bus_angle_direction(
    case: GridCase, bus_number: int, constraints: np.ndarray
) -> np.ndarray:
    """Return a unit-norm feasible state direction targeting one bus angle."""
    bus_columns = np.flatnonzero(case.non_slack_buses == bus_number)
    if bus_columns.size != 1:
        raise ValueError(f"bus {bus_number} is not a non-reference bus")
    direction = np.zeros(case.bus_count - 1)
    direction[bus_columns[0]] = 1.0
    return project_direction_into_constraints(direction, constraints)


def embed_dc_attack_in_ac(
    case: GridCase,
    dc_attack: np.ndarray,
    injection_count: int,
) -> np.ndarray:
    """Map DC P/angle attack entries into matching positions of AC data."""
    ac_count = 2 * injection_count + 4 * case.branch_count + 2 * case.bus_count
    embedded = np.zeros(ac_count)
    dc_flow_count = 2 * case.branch_count
    embedded[:injection_count] = dc_attack[:injection_count]
    embedded[2 * injection_count : 2 * injection_count + dc_flow_count] = dc_attack[
        injection_count : injection_count + dc_flow_count
    ]
    embedded[-case.bus_count :] = dc_attack[-case.bus_count :]
    return embedded


def ac_jacobian_attack(
    state_shift: np.ndarray,
    jacobian: np.ndarray,
) -> np.ndarray:
    """Construct the first-order AC measurement change J(state) times shift."""
    return jacobian @ state_shift


def nonlinear_ac_attack(
    model: Callable[[np.ndarray], np.ndarray],
    state: np.ndarray,
    state_shift: np.ndarray,
) -> np.ndarray:
    """Construct the exact nonlinear AC measurement change h(x+c)-h(x)."""
    return model(state + state_shift) - model(state)
