"""Reproducible baseline, attack and Monte Carlo experiment functions."""

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import chi2

from .attacks import (
    ac_jacobian_attack,
    bus_angle_direction,
    embed_dc_attack_in_ac,
    nonlinear_ac_attack,
)
from .case import GridCase, load_case
from .config import (
    ATTACK_BUS_NUMBER,
    ATTACK_MAGNITUDES_RAD,
    DETECTION_PROBABILITY,
    JACOBIAN_STEP,
    NOISE_LEVELS_PU,
    RANDOM_SEED,
    ZERO_INJECTION_TOL_PU,
)
from .estimation import (
    Estimate,
    EstimationError,
    estimate_ac,
    estimate_dc,
    residual_statistics,
)
from .models import (
    ac_measurements,
    dc_measurement_matrix,
    dc_measurements,
    dc_zero_injection_matrix,
    find_injection_buses,
    find_zero_injection_buses,
    numerical_jacobian,
    state_from_voltage,
    voltage_from_state,
    zero_injection_values,
)
from .network import build_ybus
from .power_flow import solve_power_flow


@dataclass(frozen=True)
class ExperimentContext:
    """Prepared IEEE 57-bus models and dimensions shared by experiments."""

    case: GridCase
    ybus: np.ndarray
    voltage_true: np.ndarray
    state_true: np.ndarray
    injection_buses: np.ndarray
    zero_buses: np.ndarray
    ac_true: np.ndarray
    dc_true: np.ndarray
    dc_matrix: np.ndarray
    dc_constraints: np.ndarray
    ac_constraint_jacobian: np.ndarray
    ac_degrees_freedom: int
    dc_degrees_freedom: int
    ac_attack_direction: np.ndarray

    def ac_model(self, state: np.ndarray) -> np.ndarray:
        """Evaluate h(x); powers and voltage magnitudes are p.u., angles rad."""
        voltage = voltage_from_state(state, self.case)
        return ac_measurements(
            self.case,
            voltage,
            self.injection_buses,
            ybus=self.ybus,
        )

    def ac_constraints(self, state: np.ndarray) -> np.ndarray:
        """Evaluate zero-injection P/Q constraints in per unit."""
        return zero_injection_values(
            self.case,
            state,
            self.zero_buses,
            ybus=self.ybus,
        )


def build_context(case: GridCase | None = None) -> ExperimentContext:
    """Solve the AC operating point and prepare the AC/DC measurement models."""
    network = load_case() if case is None else case
    admittance = build_ybus(network)
    voltage_true = solve_power_flow(network)
    state_true = state_from_voltage(voltage_true, network)
    injection_buses = find_injection_buses(network, ZERO_INJECTION_TOL_PU)
    zero_buses = find_zero_injection_buses(network, injection_buses)

    ac_true = ac_measurements(network, voltage_true, injection_buses, ybus=admittance)
    angles_true = np.angle(voltage_true)
    dc_true = dc_measurements(network, angles_true, injection_buses)
    dc_matrix = dc_measurement_matrix(network, injection_buses)
    dc_constraints = dc_zero_injection_matrix(network, zero_buses)

    def ac_constraints(state: np.ndarray) -> np.ndarray:
        """Evaluate zero-bus active/reactive injections in per unit."""
        return zero_injection_values(network, state, zero_buses, ybus=admittance)

    constraint_jacobian = numerical_jacobian(ac_constraints, state_true, JACOBIAN_STEP)
    ac_constraint_rank = np.linalg.matrix_rank(constraint_jacobian)
    dc_constraint_rank = np.linalg.matrix_rank(dc_constraints)
    ac_df = ac_true.size - (state_true.size - int(ac_constraint_rank))
    dc_df = dc_true.size - (dc_matrix.shape[1] - int(dc_constraint_rank))

    joint_angle_constraints = np.vstack(
        (
            constraint_jacobian[:, : network.bus_count - 1],
            dc_constraints,
        )
    )
    angle_direction = bus_angle_direction(
        network,
        ATTACK_BUS_NUMBER,
        joint_angle_constraints,
    )
    ac_direction = np.r_[
        angle_direction,
        np.zeros(network.bus_count),
    ]

    return ExperimentContext(
        case=network,
        ybus=admittance,
        voltage_true=voltage_true,
        state_true=state_true,
        injection_buses=injection_buses,
        zero_buses=zero_buses,
        ac_true=ac_true,
        dc_true=dc_true,
        dc_matrix=dc_matrix,
        dc_constraints=dc_constraints,
        ac_constraint_jacobian=constraint_jacobian,
        ac_degrees_freedom=ac_df,
        dc_degrees_freedom=dc_df,
        ac_attack_direction=ac_direction,
    )


def _dc_noise_from_ac(
    context: ExperimentContext,
    ac_noise: np.ndarray,
) -> np.ndarray:
    """Select the active-power and angle noise used by the DC estimator."""
    injection_count = context.injection_buses.size
    branch_count = context.case.branch_count
    bus_count = context.case.bus_count
    flow_count = 2 * branch_count
    return np.r_[
        ac_noise[:injection_count],
        ac_noise[2 * injection_count : 2 * injection_count + flow_count],
        ac_noise[-bus_count:],
    ]


def _fit_ac(
    context: ExperimentContext,
    measurements: np.ndarray,
    initial_state: np.ndarray | None = None,
    sigma_pu: float = 0.01,
) -> tuple[Estimate, float, float]:
    """Fit AC state and calculate its statistic and maximum normalized residual."""
    start = (
        np.r_[np.zeros(context.case.bus_count - 1), np.ones(context.case.bus_count)]
        if initial_state is None
        else initial_state
    )
    estimate = estimate_ac(
        context.case,
        measurements,
        start,
        context.injection_buses,
        context.zero_buses,
        sigma_pu,
    )
    jacobian = numerical_jacobian(context.ac_model, estimate.state, JACOBIAN_STEP)
    constraints = numerical_jacobian(
        context.ac_constraints, estimate.state, JACOBIAN_STEP
    )
    statistic, largest = residual_statistics(
        measurements,
        context.ac_model(estimate.state),
        jacobian,
        sigma_pu,
        constraints,
    )
    return estimate, statistic, largest


def _fit_dc(
    context: ExperimentContext,
    measurements: np.ndarray,
    sigma_pu: float,
) -> tuple[Estimate, float, float]:
    """Fit DC state and calculate its statistic and maximum normalized residual."""
    estimate = estimate_dc(
        context.dc_matrix,
        measurements,
        context.dc_constraints,
        sigma_pu,
    )
    statistic, largest = residual_statistics(
        measurements,
        context.dc_matrix @ estimate.state,
        context.dc_matrix,
        sigma_pu,
        context.dc_constraints,
    )
    return estimate, statistic, largest


def _result_row(
    dataset: str,
    estimator_name: str,
    attack_name: str,
    magnitude: float,
    estimate: Estimate,
    statistic: float,
    largest_residual: float,
    threshold: float,
    state_change: float,
    bus2_angle_change: float,
) -> dict[str, Any]:
    """Standardize an experiment result row for CSV output."""
    return {
        "dataset": dataset,
        "estimator": estimator_name,
        "attack": attack_name,
        "attack_magnitude_rad": f"{magnitude:.9g}",
        "test_statistic": f"{statistic:.12g}",
        "threshold_95": f"{threshold:.12g}",
        "largest_normalized_residual": f"{largest_residual:.12g}",
        "bus2_angle_change_rad": f"{bus2_angle_change:.12g}",
        "state_change_norm": f"{state_change:.12g}",
        "iterations": estimate.iterations,
        "residual_norm": f"{estimate.residual_norm:.12g}",
        "status": "converged",
        "error": "",
    }


def run_baseline(
    context: ExperimentContext,
    sigma_pu: float = NOISE_LEVELS_PU[0],
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Run one paired baseline draw and report AC and DC bad-data statistics."""
    rng = np.random.default_rng(seed)
    ac_noise = sigma_pu * rng.standard_normal(context.ac_true.size)
    ac_measurements = context.ac_true + ac_noise
    dc_measurements_with_noise = context.dc_true + _dc_noise_from_ac(context, ac_noise)

    ac_estimate, ac_statistic, ac_largest = _fit_ac(
        context, ac_measurements, sigma_pu=sigma_pu
    )
    dc_estimate, dc_statistic, dc_largest = _fit_dc(
        context, dc_measurements_with_noise, sigma_pu
    )
    ac_threshold = _chi_square_threshold(context.ac_degrees_freedom)
    dc_threshold = _chi_square_threshold(context.dc_degrees_freedom)
    ac_bus2_column = int(
        np.flatnonzero(context.case.non_slack_buses == ATTACK_BUS_NUMBER)[0]
    )

    shared = {
        "seed": seed,
        "sigma_pu": sigma_pu,
        "ac_measurement_count": context.ac_true.size,
        "dc_measurement_count": context.dc_true.size,
        "ac_degrees_freedom": context.ac_degrees_freedom,
        "dc_degrees_freedom": context.dc_degrees_freedom,
    }
    return [
        {
            **shared,
            "estimator": "AC",
            "test_statistic": f"{ac_statistic:.12g}",
            "threshold_95": f"{ac_threshold:.12g}",
            "largest_normalized_residual": f"{ac_largest:.12g}",
            "iterations": ac_estimate.iterations,
            "residual_norm": f"{ac_estimate.residual_norm:.12g}",
            "status": "converged",
        },
        {
            **shared,
            "estimator": "DC",
            "test_statistic": f"{dc_statistic:.12g}",
            "threshold_95": f"{dc_threshold:.12g}",
            "largest_normalized_residual": f"{dc_largest:.12g}",
            "iterations": dc_estimate.iterations,
            "residual_norm": f"{dc_estimate.residual_norm:.12g}",
            "status": "converged",
        },
    ]


def _chi_square_threshold(degrees_freedom: int) -> float:
    """Return the configured 95-percent chi-square threshold."""
    return float(chi2.ppf(DETECTION_PROBABILITY, degrees_freedom))


def run_dc_attack_comparison(
    context: ExperimentContext,
    sigma_pu: float = NOISE_LEVELS_PU[0],
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Compare one DC-designed attack on the DC and AC estimators."""
    rng = np.random.default_rng(seed)
    ac_noise = sigma_pu * rng.standard_normal(context.ac_true.size)
    data_sets = (
        (
            "with_noise",
            context.ac_true + ac_noise,
            context.dc_true + _dc_noise_from_ac(context, ac_noise),
        ),
        ("without_noise", context.ac_true, context.dc_true),
    )
    angle_direction = context.ac_attack_direction[: context.case.bus_count - 1]
    ac_bus2_column = int(
        np.flatnonzero(context.case.non_slack_buses == ATTACK_BUS_NUMBER)[0]
    )
    results = []

    for data_name, ac_base, dc_base in data_sets:
        ac_baseline, ac_base_j, ac_base_residual = _fit_ac(
            context, ac_base, sigma_pu=sigma_pu
        )
        dc_baseline, dc_base_j, dc_base_residual = _fit_dc(context, dc_base, sigma_pu)
        results.append(
            _result_row(
                data_name,
                "AC",
                "none",
                0.0,
                ac_baseline,
                ac_base_j,
                ac_base_residual,
                _chi_square_threshold(context.ac_degrees_freedom),
                0.0,
                0.0,
            )
        )
        results.append(
            _result_row(
                data_name,
                "DC",
                "none",
                0.0,
                dc_baseline,
                dc_base_j,
                dc_base_residual,
                _chi_square_threshold(context.dc_degrees_freedom),
                0.0,
                0.0,
            )
        )
        for magnitude in ATTACK_MAGNITUDES_RAD:
            dc_attack = context.dc_matrix @ (magnitude * angle_direction)
            ac_attack = embed_dc_attack_in_ac(
                context.case,
                dc_attack,
                context.injection_buses.size,
            )
            ac_measurements_attacked = ac_base + ac_attack
            dc_measurements_attacked = dc_base + dc_attack

            try:
                ac_estimate, ac_j, ac_residual = _fit_ac(
                    context,
                    ac_measurements_attacked,
                    initial_state=ac_baseline.state,
                    sigma_pu=sigma_pu,
                )
                results.append(
                    _result_row(
                        data_name,
                        "AC",
                        "DC-designed",
                        magnitude,
                        ac_estimate,
                        ac_j,
                        ac_residual,
                        _chi_square_threshold(context.ac_degrees_freedom),
                        float(np.linalg.norm(ac_estimate.state - ac_baseline.state)),
                        float(
                            ac_estimate.state[ac_bus2_column]
                            - ac_baseline.state[ac_bus2_column]
                        ),
                    )
                )
            except EstimationError as error:
                results.append(
                    _failed_result(data_name, "AC", "DC-designed", magnitude, error)
                )

            dc_estimate, dc_j, dc_residual = _fit_dc(
                context, dc_measurements_attacked, sigma_pu
            )
            results.append(
                _result_row(
                    data_name,
                    "DC",
                    "DC-designed",
                    magnitude,
                    dc_estimate,
                    dc_j,
                    dc_residual,
                    _chi_square_threshold(context.dc_degrees_freedom),
                    float(np.linalg.norm(dc_estimate.state - dc_baseline.state)),
                    float(
                        dc_estimate.state[ac_bus2_column]
                        - dc_baseline.state[ac_bus2_column]
                    ),
                )
            )
    for row in results:
        row["seed"] = seed
        row["sigma_pu"] = sigma_pu
    return results


def _failed_result(
    dataset: str,
    estimator_name: str,
    attack_name: str,
    magnitude: float,
    error: EstimationError,
) -> dict[str, Any]:
    """Return an explicit non-convergence row for attack-sweep outputs."""
    return {
        "dataset": dataset,
        "estimator": estimator_name,
        "attack": attack_name,
        "attack_magnitude_rad": f"{magnitude:.9g}",
        "test_statistic": "",
        "threshold_95": "",
        "largest_normalized_residual": "",
        "bus2_angle_change_rad": "",
        "state_change_norm": "",
        "iterations": "",
        "residual_norm": "",
        "status": "non_convergent",
        "error": str(error),
    }


def run_ac_attack_sweep(
    context: ExperimentContext,
    sigma_pu: float = NOISE_LEVELS_PU[0],
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Compare DC, AC-Jacobian and nonlinear attacks with/without noise."""
    rng = np.random.default_rng(seed)
    noise = sigma_pu * rng.standard_normal(context.ac_true.size)
    data_sets = (
        ("with_noise", context.ac_true + noise),
        ("without_noise", context.ac_true),
    )
    results = []
    bus2_column = int(
        np.flatnonzero(context.case.non_slack_buses == ATTACK_BUS_NUMBER)[0]
    )
    ac_threshold = _chi_square_threshold(context.ac_degrees_freedom)

    for data_name, base_measurements in data_sets:
        baseline_state = (
            _fit_ac(context, base_measurements, sigma_pu=sigma_pu)[0].state
            if data_name == "with_noise"
            else context.state_true
        )
        jacobian = numerical_jacobian(context.ac_model, baseline_state, JACOBIAN_STEP)

        for magnitude in ATTACK_MAGNITUDES_RAD:
            state_shift = magnitude * context.ac_attack_direction
            dc_attack = context.dc_matrix @ (
                magnitude * context.ac_attack_direction[: context.case.bus_count - 1]
            )
            embedded_dc_attack = embed_dc_attack_in_ac(
                context.case,
                dc_attack,
                context.injection_buses.size,
            )
            attacks = (
                ("DC-designed", embedded_dc_attack),
                ("AC-Jacobian", ac_jacobian_attack(state_shift, jacobian)),
                (
                    "nonlinear AC",
                    nonlinear_ac_attack(context.ac_model, baseline_state, state_shift),
                ),
            )

            for attack_name, attack in attacks:
                attacked_measurements = base_measurements + attack
                try:
                    estimate, statistic, largest_residual = _fit_ac(
                        context,
                        attacked_measurements,
                        initial_state=baseline_state,
                        sigma_pu=sigma_pu,
                    )
                except EstimationError as error:
                    results.append(
                        _failed_result(data_name, "AC", attack_name, magnitude, error)
                    )
                    continue
                results.append(
                    _result_row(
                        data_name,
                        "AC",
                        attack_name,
                        magnitude,
                        estimate,
                        statistic,
                        largest_residual,
                        ac_threshold,
                        float(np.linalg.norm(estimate.state - baseline_state)),
                        float(
                            estimate.state[bus2_column] - baseline_state[bus2_column]
                        ),
                    )
                )
    for row in results:
        row["seed"] = seed
        row["sigma_pu"] = sigma_pu
    return results


def run_false_alarm_draws(
    draws: int,
    seed: int = RANDOM_SEED,
) -> list[dict[str, Any]]:
    """Run paired AC/DC noise draws at each configured standard deviation."""
    if draws < 1:
        raise ValueError("draw count must be at least one")

    context = build_context()
    rng = np.random.default_rng(seed)
    initial_ac_state = np.r_[
        np.zeros(context.case.bus_count - 1),
        np.ones(context.case.bus_count),
    ]
    results = []
    for sigma_pu in NOISE_LEVELS_PU:
        for draw in range(draws):
            noise_ac = sigma_pu * rng.standard_normal(context.ac_true.size)
            measurements_ac = context.ac_true + noise_ac
            measurements_dc = context.dc_true + _dc_noise_from_ac(context, noise_ac)
            ac_result: dict[str, Any] = {
                "ac_test_statistic": "",
                "ac_iterations": "",
                "ac_residual_norm": "",
                "ac_status": "converged",
                "ac_error": "",
            }
            try:
                ac_estimate, ac_j, _ = _fit_ac(
                    context,
                    measurements_ac,
                    initial_state=initial_ac_state,
                    sigma_pu=sigma_pu,
                )
                ac_result.update(
                    {
                        "ac_test_statistic": f"{ac_j:.12g}",
                        "ac_iterations": ac_estimate.iterations,
                        "ac_residual_norm": f"{ac_estimate.residual_norm:.12g}",
                    }
                )
            except EstimationError as error:
                ac_result.update(
                    {
                        "ac_status": "non_convergent",
                        "ac_error": str(error),
                    }
                )

            dc_estimate, dc_j, _ = _fit_dc(context, measurements_dc, sigma_pu)
            results.append(
                {
                    "seed": seed,
                    "sigma_pu": sigma_pu,
                    "draw": draw,
                    "ac_degrees_freedom": context.ac_degrees_freedom,
                    "dc_degrees_freedom": context.dc_degrees_freedom,
                    **ac_result,
                    "dc_test_statistic": f"{dc_j:.12g}",
                    "dc_iterations": dc_estimate.iterations,
                    "dc_residual_norm": f"{dc_estimate.residual_norm:.12g}",
                }
            )
    return results


def summarize_false_alarm_draws(
    samples: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize sample means, variances and 95-percent false-alarm rates."""
    summaries = []
    for sigma_pu in NOISE_LEVELS_PU:
        selected = [row for row in samples if float(row["sigma_pu"]) == sigma_pu]
        ac_values = np.asarray(
            [
                float(row["ac_test_statistic"])
                for row in selected
                if row["ac_status"] == "converged"
            ]
        )
        dc_values = np.asarray([float(row["dc_test_statistic"]) for row in selected])
        ac_df = int(selected[0]["ac_degrees_freedom"]) if selected else 0
        dc_df = int(selected[0]["dc_degrees_freedom"]) if selected else 0
        ac_threshold = float(chi2.ppf(DETECTION_PROBABILITY, ac_df))
        dc_threshold = float(chi2.ppf(DETECTION_PROBABILITY, dc_df))
        summaries.append(
            {
                "sigma_pu": sigma_pu,
                "draws": len(selected),
                "ac_successful_draws": ac_values.size,
                "ac_non_convergent_draws": len(selected) - ac_values.size,
                "ac_degrees_freedom": ac_df if selected else "",
                "ac_mean": float(np.mean(ac_values)) if ac_values.size else "",
                "ac_variance": float(np.var(ac_values)) if ac_values.size else "",
                "ac_false_alarm_rate": (
                    float(np.mean(ac_values > ac_threshold)) if ac_values.size else ""
                ),
                "dc_degrees_freedom": dc_df if selected else "",
                "dc_mean": float(np.mean(dc_values)) if dc_values.size else "",
                "dc_variance": float(np.var(dc_values)) if dc_values.size else "",
                "dc_false_alarm_rate": float(np.mean(dc_values > dc_threshold)),
            }
        )
    return summaries
