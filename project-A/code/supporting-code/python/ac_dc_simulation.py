"""Combined Q4/Q5 simulation for the IEEE 57-bus system.

Run from this directory:

    python ac_dc_simulation.py

Use ``--draws N`` for a shorter test run. The assignment uses 2000 draws.
Generated files are saved in a unique ``results`` subdirectory for each run.
"""
import argparse
import csv
import os
from datetime import datetime

import numpy as np
from scipy.linalg import null_space
from scipy.optimize import root
from scipy.stats import chi2

from common import branch_flows, bus_injections, load_case, ybus


NOISE_LEVELS = (0.01, 0.02, 0.05, 0.1)
ATTACK_LEVELS = np.logspace(-4, 0, 9)
ZERO_TOL = 1e-8
RANDOM_SEED = 42#20261120


# --- AC power flow ----------------------------------------------------------

def solve_power_flow(net):
    """Solve the AC power flow with bus 1 as the reference bus."""
    Y = ybus(net)
    n = net["n"]
    slack = net["slack"] - 1
    pq_buses = np.flatnonzero(net["bus_type"] == 1)
    angle_buses = np.asarray([i for i in range(n) if i != slack])

    p_specified = net["Pg"] - net["Pd"]
    q_specified = net["Qg"] - net["Qd"]

    def voltage_from_power_flow_state(power_flow_state):
        angles = np.zeros(n)
        angles[slack] = net["Va"][slack]
        angles[angle_buses] = power_flow_state[: n - 1]

        magnitudes = net["Vm"].copy()
        magnitudes[pq_buses] = power_flow_state[n - 1:]
        return magnitudes * np.exp(1j * angles)

    def mismatch(power_flow_state):
        voltage = voltage_from_power_flow_state(power_flow_state)
        calculated = voltage * np.conj(Y @ voltage)

        active_error = (calculated.real - p_specified)[angle_buses]
        reactive_error = (calculated.imag - q_specified)[pq_buses]
        return np.r_[active_error, reactive_error]

    initial_state = np.r_[net["Va"][angle_buses], net["Vm"][pq_buses]]
    result = root(mismatch, initial_state, method="hybr", tol=1e-10)

    if not result.success or np.linalg.norm(mismatch(result.x), np.inf) > 1e-7:
        raise RuntimeError(f"AC power flow failed: {result.message}")

    return voltage_from_power_flow_state(result.x)


# --- State and measurement models ------------------------------------------

def state_from_voltage(voltage, keep):
    """Return [non-slack angles, voltage magnitudes]."""
    return np.r_[np.angle(voltage[keep]), np.abs(voltage)]


def voltage_from_state(state, n, keep):
    """Convert [non-slack angles, voltage magnitudes] to complex voltages."""
    angles = np.zeros(n)
    angles[keep] = state[: n - 1]
    magnitudes = state[n - 1:]
    return magnitudes * np.exp(1j * angles)


def ac_measurements(net, voltage, injection_buses, admittance=None):
    """Return the AC measurement vector in a fixed order."""
    injections = bus_injections(net, voltage, admittance)
    flows = branch_flows(net, voltage)

    active_flow_from = flows[:, 0].real
    active_flow_to = flows[:, 1].real
    reactive_flow_from = flows[:, 0].imag
    reactive_flow_to = flows[:, 1].imag

    return np.r_[
        injections[injection_buses].real,
        injections[injection_buses].imag,
        active_flow_from,
        active_flow_to,
        reactive_flow_from,
        reactive_flow_to,
        np.abs(voltage),
        np.angle(voltage),
    ]


def dc_measurements(net, theta, injection_buses):
    """Return DC injections, flows, and angle measurements."""
    n = net["n"]
    active_injections = np.zeros(n)
    flow_from = []
    flow_to = []

    for f, t, x in zip(net["frm"], net["to"], net["x"]):
        flow = (theta[f - 1] - theta[t - 1]) / x
        active_injections[f - 1] += flow
        active_injections[t - 1] -= flow
        flow_from.append(flow)
        flow_to.append(-flow)

    return np.r_[
        active_injections[injection_buses],
        flow_from,
        flow_to,
        theta,
    ]


def ac_measurement_labels(net, injection_buses):
    labels = [f"P{i + 1}" for i in injection_buses]
    labels += [f"Q{i + 1}" for i in injection_buses]
    labels += [f"P{f},{t}" for f, t in zip(net["frm"], net["to"])]
    labels += [f"P{t},{f}" for f, t in zip(net["frm"], net["to"])]
    labels += [f"Q{f},{t}" for f, t in zip(net["frm"], net["to"])]
    labels += [f"Q{t},{f}" for f, t in zip(net["frm"], net["to"])]
    labels += [f"V{i + 1}" for i in range(net["n"])]
    labels += [f"theta{i + 1}" for i in range(net["n"])]
    return labels


def dc_measurement_matrix(net, injection_buses):
    """Build the linear DC matrix in the same order as dc_measurements."""
    n = net["n"]
    rows = []

    # Active-power injection rows.
    for bus in injection_buses:
        row = np.zeros(n - 1)
        for f, t, x in zip(net["frm"], net["to"], net["x"]):
            y = 1.0 / x
            if bus == f - 1:
                if f != 1:
                    row[f - 2] += y
                if t != 1:
                    row[t - 2] -= y
            elif bus == t - 1:
                if t != 1:
                    row[t - 2] += y
                if f != 1:
                    row[f - 2] -= y
        rows.append(row)

    # Active-power flow rows, first from f to t and then from t to f.
    flow_from_rows = []
    flow_to_rows = []
    for f, t, x in zip(net["frm"], net["to"], net["x"]):
        row = np.zeros(n - 1)
        y = 1.0 / x
        if f != 1:
            row[f - 2] += y
        if t != 1:
            row[t - 2] -= y
        flow_from_rows.append(row)
        flow_to_rows.append(-row)

    rows.extend(flow_from_rows)
    rows.extend(flow_to_rows)

    # Angle measurements include the fixed zero angle at the slack bus.
    angle_rows = np.zeros((n, n - 1))
    angle_rows[1:, :] = np.eye(n - 1)
    rows.extend(angle_rows)
    return np.asarray(rows)


def numerical_jacobian(model, state):
    """Calculate a central-difference Jacobian for a nonlinear model."""
    values = model(state)
    jacobian = np.empty((values.size, state.size))
    step = 1e-6

    for column in range(state.size):
        change = np.zeros_like(state)
        change[column] = step
        plus = model(state + change)
        minus = model(state - change)
        jacobian[:, column] = (plus - minus) / (2 * step)

    return jacobian


# --- State estimators -------------------------------------------------------

def estimate_ac(net, measurements, initial_state, injection_buses,
                zero_buses, sigma, admittance=None):
    """Estimate the AC state with constrained Gauss-Newton WLS."""
    n = net["n"]
    keep = np.asarray(net["keep"]) - 1

    def model(state):
        voltage = voltage_from_state(state, n, keep)
        return ac_measurements(net, voltage, injection_buses, admittance)

    def zero_injection_values(state):
        voltage = voltage_from_state(state, n, keep)
        injections = bus_injections(net, voltage, admittance)
        return np.r_[
            injections[zero_buses].real,
            injections[zero_buses].imag,
        ]

    state = initial_state.copy()

    for _ in range(40):
        predicted = model(state)
        residual = measurements - predicted
        jacobian = numerical_jacobian(model, state)

        constraints = zero_injection_values(state)
        constraint_jacobian = numerical_jacobian(
            zero_injection_values, state)

        gain = (jacobian.T @ jacobian) / sigma**2
        right_side = (jacobian.T @ residual) / sigma**2

        if constraint_jacobian.size:
            constraint_count = constraints.size
            kkt = np.block([
                [gain, constraint_jacobian.T],
                [constraint_jacobian,
                 np.zeros((constraint_count, constraint_count))],
            ])
            update = np.linalg.solve(
                kkt, np.r_[right_side, -constraints])
            delta = update[: state.size]
        else:
            delta = np.linalg.solve(gain, right_side)

        state += delta
        if np.linalg.norm(delta, np.inf) < 1e-9:
            return state

    raise RuntimeError("constrained AC WLS did not converge")


def estimate_dc(matrix, measurements, constraints, sigma):
    """Estimate the DC state with constrained linear WLS."""
    gain = (matrix.T @ matrix) / sigma**2
    right_side = (matrix.T @ measurements) / sigma**2

    if constraints.size:
        constraint_count = constraints.shape[0]
        kkt = np.block([
            [gain, constraints.T],
            [constraints,
             np.zeros((constraint_count, constraint_count))],
        ])
        solution = np.linalg.solve(
            kkt, np.r_[right_side, np.zeros(constraint_count)])
        return solution[: matrix.shape[1]]

    return np.linalg.solve(gain, right_side)


def residual_statistics(measurements, predicted, jacobian, sigma,
                        constraint_jacobian=None):
    """Return the test statistic and largest normalized residual."""
    residual = measurements - predicted

    if constraint_jacobian is not None and constraint_jacobian.size:
        free_states = null_space(constraint_jacobian)
        tangent_matrix = jacobian @ free_states
    else:
        tangent_matrix = jacobian

    projection = tangent_matrix @ np.linalg.solve(
        tangent_matrix.T @ tangent_matrix,
        tangent_matrix.T,
    )
    covariance = sigma**2 * (np.eye(measurements.size) - projection)
    normalized = np.abs(residual) / np.sqrt(
        np.maximum(np.diag(covariance), 1e-14))
    statistic = residual @ residual / sigma**2
    return statistic, normalized.max()


# --- Simulation helpers -----------------------------------------------------

def make_noise_for_dc(ac_noise, injection_count, branch_count, bus_count):
    """Select P and angle noise from the common AC noise vector."""
    flow_count = 2 * branch_count
    return np.r_[
        ac_noise[:injection_count],
        ac_noise[2 * injection_count:2 * injection_count + flow_count],
        ac_noise[-bus_count:],
    ]


def make_dc_attack(ac_size, dc_attack, injection_count, branch_count,
                   bus_count):
    """Embed a DC attack in the matching AC measurement positions."""
    flow_count = 2 * branch_count
    attack = np.zeros(ac_size)
    attack[:injection_count] = dc_attack[:injection_count]
    attack[
        2 * injection_count:2 * injection_count + flow_count
    ] = dc_attack[injection_count:injection_count + flow_count]
    attack[-bus_count:] = dc_attack[-bus_count:]
    return attack


def constrained_direction(direction, constraints):
    """Project a state direction into the zero-constraint space."""
    if constraints.size:
        correction = constraints.T @ np.linalg.lstsq(
            constraints @ constraints.T,
            constraints @ direction,
            rcond=None,
        )[0]
        direction = direction - correction
    return direction / np.linalg.norm(direction)


def print_false_alarm_results(samples, sigma, ac_df, dc_df):
    ac_values, dc_values = samples
    ac_threshold = chi2.ppf(0.95, ac_df)
    dc_threshold = chi2.ppf(0.95, dc_df)
    ac_false_alarms = np.mean(np.asarray(ac_values) > ac_threshold)
    dc_false_alarms = np.mean(np.asarray(dc_values) > dc_threshold)

    print(f"\nfalse-alarm study sigma={sigma:.2f}: "
          f"{len(ac_values)} successful draws")
    print(f"AC mean={np.mean(ac_values):.2f}, "
          f"variance={np.var(ac_values):.2f}, df={ac_df}, "
          f"false alarms={ac_false_alarms:.4f}")
    print(f"DC mean={np.mean(dc_values):.2f}, "
          f"variance={np.var(dc_values):.2f}, df={dc_df}, "
          f"false alarms={dc_false_alarms:.4f}")


def write_latex_table(filename, caption, label, columns, rows):
    """Write a small booktabs-style LaTeX table."""
    with open(filename, "w", encoding="utf-8") as file:
        file.write("\\begin{table}[htbp]\n")
        file.write("\\centering\n")
        file.write(f"\\caption{{{caption}}}\n")
        file.write(f"\\label{{{label}}}\n")
        file.write("\\begin{tabular}{" + " ".join(
            ["l"] * len(columns)) + "}\n")
        file.write("\\toprule\n")
        file.write(" & ".join(columns) + " \\\\\n")
        file.write("\\midrule\n")
        for row in rows:
            file.write(" & ".join(str(value) for value in row))
            file.write(" \\\\\n")
        file.write("\\bottomrule\n")
        file.write("\\end{tabular}\n")
        file.write("\\end{table}\n")


def create_output_directory(draws):
    os.makedirs("results", exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    base_name = f"{draws}_draws_per_noise_{timestamp}"
    suffix = 0

    while True:
        run_name = base_name if suffix == 0 else f"{base_name}_{suffix}"
        output_dir = os.path.join("results", run_name)
        try:
            os.mkdir(output_dir)
            return output_dir
        except FileExistsError:
            suffix += 1


# --- Main simulation --------------------------------------------------------

def main(draws):
    net = load_case()
    output_dir = create_output_directory(draws)
    print(f"Results directory: {output_dir}")
    admittance = ybus(net)
    n = net["n"]
    keep = np.asarray(net["keep"]) - 1
    rng = np.random.default_rng(RANDOM_SEED)

    voltage_true = solve_power_flow(net)
    state_true = state_from_voltage(voltage_true, keep)
    theta_true = state_true[: n - 1]

    active_specified = net["Pg"] - net["Pd"]
    reactive_specified = net["Qg"] - net["Qd"]
    injection_buses = np.flatnonzero(
        (np.abs(active_specified) > ZERO_TOL)
        | (np.abs(reactive_specified) > ZERO_TOL))
    zero_buses = np.asarray([
        bus for bus in range(n) if bus not in set(injection_buses)])

    ac_true = ac_measurements(
        net, voltage_true, injection_buses, admittance)
    ac_labels = ac_measurement_labels(net, injection_buses)
    dc_true = dc_measurements(
        net, np.r_[0.0, theta_true], injection_buses)
    dc_matrix = dc_measurement_matrix(net, injection_buses)
    dc_zero_constraints = dc_measurement_matrix(
        net, zero_buses)[: zero_buses.size]

    def ac_model(state):
        voltage = voltage_from_state(state, n, keep)
        return ac_measurements(net, voltage, injection_buses, admittance)

    def ac_zero_injections(state):
        voltage = voltage_from_state(state, n, keep)
        injections = bus_injections(net, voltage, admittance)
        return np.r_[
            injections[zero_buses].real,
            injections[zero_buses].imag,
        ]

    ac_constraint_jacobian = numerical_jacobian(
        ac_zero_injections, state_true)
    ac_constraint_rank = np.linalg.matrix_rank(ac_constraint_jacobian)
    dc_constraint_rank = np.linalg.matrix_rank(dc_zero_constraints)
    ac_df = ac_true.size - (state_true.size - ac_constraint_rank)
    dc_df = dc_true.size - (theta_true.size - dc_constraint_rank)
    print(f"AC constraint rank: {ac_constraint_rank}; "
          f"DC constraint rank: {dc_constraint_rank}")
    print(f"AC degrees of freedom: {ac_df}; "
          f"DC degrees of freedom: {dc_df}")

    print(f"AC solution: {n} buses, {net['nb']} branches")
    print(f"AC measurements: {ac_true.size}; "
          f"DC measurements: {dc_true.size}")
    print(f"AC states: {state_true.size}; "
          f"DC states: {theta_true.size}")
    print(f"non-zero-injection buses: {injection_buses.size}; "
          f"zero-injection buses: {zero_buses.size}")
    print(f"random seed: {RANDOM_SEED}")
    print(ac_df, "AC degrees of freedom; "
          f"{dc_df} DC degrees of freedom")

    # --- Q4: common state direction and baseline comparison ----------------
    dc_direction = np.zeros(n - 1)
    dc_direction[0] = 1.0       # angle at bus 2; bus 1 is the reference
    dc_direction = constrained_direction(
        dc_direction, dc_zero_constraints)
    ac_direction = np.r_[dc_direction, np.zeros(n)]

    print(f"bus-2 direction: DC {dc_direction[0]:.6f}, "
          f"AC {ac_direction[0]:.6f}")

    initial_ac_state = np.r_[np.zeros(n - 1), np.ones(n)]
    baseline_results = []
    baseline_table_rows = []

    for sigma in NOISE_LEVELS:
        noise_ac = sigma * rng.standard_normal(ac_true.size)
        measurements_ac = ac_true + noise_ac
        noise_dc = make_noise_for_dc(
            noise_ac, injection_buses.size, net["nb"], n)
        measurements_dc = dc_true + noise_dc

        try:
            estimate_ac_state = estimate_ac(
                net,
                measurements_ac,
                initial_ac_state,
                injection_buses,
                zero_buses,
                sigma,
                admittance=admittance,
            )
        except RuntimeError:
            print(f"sigma={sigma:.2f}: AC estimator did not converge")
            continue

        ac_jacobian = numerical_jacobian(ac_model, estimate_ac_state)
        ac_constraints = numerical_jacobian(
            ac_zero_injections, estimate_ac_state)
        ac_statistic, ac_largest_residual = residual_statistics(
            measurements_ac,
            ac_model(estimate_ac_state),
            ac_jacobian,
            sigma,
            ac_constraints,
        )

        estimate_dc_state = estimate_dc(
            dc_matrix,
            measurements_dc,
            dc_zero_constraints,
            sigma,
        )
        dc_statistic, dc_largest_residual = residual_statistics(
            measurements_dc,
            dc_matrix @ estimate_dc_state,
            dc_matrix,
            sigma,
            dc_zero_constraints,
        )

        print(f"sigma={sigma:.2f}: "
              f"AC J={ac_statistic:.2f}, "
              f"AC largest residual={ac_largest_residual:.2f}; "
              f"DC J={dc_statistic:.2f}, "
              f"DC largest residual={dc_largest_residual:.2f}")
        print(f"    AC threshold={chi2.ppf(0.95, ac_df):.2f}, "
              f"DC threshold={chi2.ppf(0.95, dc_df):.2f}")

        baseline_results.append((
            sigma,
            measurements_ac,
            estimate_ac_state,
        ))
        baseline_table_rows.append((
            f"{sigma:.2f}",
            f"{ac_statistic:.2f}",
            f"{chi2.ppf(0.95, ac_df):.2f}",
            f"{ac_largest_residual:.2f}",
            f"{dc_statistic:.2f}",
            f"{chi2.ppf(0.95, dc_df):.2f}",
            f"{dc_largest_residual:.2f}",
        ))

    write_latex_table(
        os.path.join(output_dir, "baseline_test_statistics.tex"),
        "Baseline AC and DC bad-data detection statistics.",
        "tab:baseline-test-statistics",
        [
            "$\\sigma$",
            "AC $J$",
            "AC threshold",
            "AC max. norm. residual",
            "DC $J$",
            "DC threshold",
            "DC max. norm. residual",
        ],
        baseline_table_rows,
    )

    # --- Q5: compare the three attack constructions ------------------------
    sigma, noisy_measurements, noisy_ac_state = baseline_results[0]
    dc_attack_direction = dc_matrix @ dc_direction
    dc_attack = make_dc_attack(
        ac_true.size,
        dc_attack_direction,
        injection_buses.size,
        net["nb"],
        n,
    )
    attack_table_rows = []
    dc_attack_table_rows = []
    attack_plot_data = {}

    for name, base_measurements, attack_state in (
            ("noise", noisy_measurements, noisy_ac_state),
            ("no_noise", ac_true, state_true)):
        print(f"\nattack sweep ({name}, sigma={sigma:.2f})")
        attack_jacobian = numerical_jacobian(ac_model, attack_state)

        for magnitude in ATTACK_LEVELS:
            state_shift = magnitude * ac_direction
            dc_baseline_measurements = (
                dc_true
                + make_noise_for_dc(
                    base_measurements - ac_true,
                    injection_buses.size,
                    net["nb"],
                    n,
                )
                if name == "noise"
                else dc_true
            )
            dc_baseline_state = estimate_dc(
                dc_matrix,
                dc_baseline_measurements,
                dc_zero_constraints,
                sigma,
            )
            dc_baseline_statistic, dc_baseline_residual = residual_statistics(
                dc_baseline_measurements,
                dc_matrix @ dc_baseline_state,
                dc_matrix,
                sigma,
                dc_zero_constraints,
            )
            dc_attacked_measurements = (
                dc_baseline_measurements
                + magnitude * dc_attack_direction
            )
            dc_attacked_state = estimate_dc(
                dc_matrix,
                dc_attacked_measurements,
                dc_zero_constraints,
                sigma,
            )
            dc_attacked_statistic, dc_attacked_residual = residual_statistics(
                dc_attacked_measurements,
                dc_matrix @ dc_attacked_state,
                dc_matrix,
                sigma,
                dc_zero_constraints,
            )
            dc_state_change = np.linalg.norm(
                dc_attacked_state - dc_baseline_state)
            dc_bus2_change = abs(
                dc_attacked_state[0] - dc_baseline_state[0])
            print(
                f"DC-designed DC-model,{name},{magnitude:.6g},"
                f"J={dc_attacked_statistic:.6f}, "
                f"largest_residual={dc_attacked_residual:.6f}, "
                f"bus2_change={dc_bus2_change:.6f}, "
                f"state_change={dc_state_change:.6f}"
            )
            dc_attack_table_rows.append((
                name,
                f"{magnitude:.6g}",
                f"{dc_baseline_statistic:.6f}",
                f"{dc_attacked_statistic:.6f}",
                f"{chi2.ppf(0.95, dc_df):.2f}",
                f"{dc_baseline_residual:.6f}",
                f"{dc_attacked_residual:.6f}",
                f"{dc_bus2_change:.6f}",
                f"{dc_state_change:.6f}",
            ))
            attacks = {
                "DC-designed": magnitude * dc_attack,
                "AC-Jacobian": magnitude * (
                    attack_jacobian @ ac_direction),
                "nonlinear AC": (
                    ac_model(attack_state + state_shift)
                    - ac_model(attack_state)
                ),
            }

            for attack_name, attack in attacks.items():
                plot_key = (name, attack_name)
                attack_plot_data.setdefault(plot_key, {
                    "magnitude": [],
                    "statistic": [],
                    "largest_residual": [],
                    "angle_change": [],
                    "state_change": [],
                })
                attacked_measurements = base_measurements + attack
                try:
                    attacked_state = estimate_ac(
                        net,
                        attacked_measurements,
                        attack_state,
                        injection_buses,
                        zero_buses,
                        sigma,
                        admittance=admittance,
                    )
                except RuntimeError:
                    print(f"{attack_name},{magnitude:.6g},non-convergent")
                    continue

                attacked_jacobian = numerical_jacobian(
                    ac_model, attacked_state)
                attacked_constraints = numerical_jacobian(
                    ac_zero_injections, attacked_state)
                statistic, largest_residual = residual_statistics(
                    attacked_measurements,
                    ac_model(attacked_state),
                    attacked_jacobian,
                    sigma,
                    attacked_constraints,
                )
                angle_change = attacked_state[0] - attack_state[0]
                state_change = np.linalg.norm(
                    attacked_state - attack_state)
                attack_plot_data[plot_key]["magnitude"].append(magnitude)
                attack_plot_data[plot_key]["statistic"].append(statistic)
                attack_plot_data[plot_key]["largest_residual"].append(
                    largest_residual)
                attack_plot_data[plot_key]["angle_change"].append(
                    abs(angle_change))
                attack_plot_data[plot_key]["state_change"].append(
                    state_change)

                print(f"{attack_name},{magnitude:.6g},"
                      f"J={statistic:.6f}, "
                      f"largest_residual={largest_residual:.6f}, "
                      f"bus2_change={angle_change:.6f}, "
                      f"state_change={state_change:.6f}")
                attack_table_rows.append((
                    name,
                    attack_name,
                    f"{magnitude:.6g}",
                    f"{statistic:.6f}",
                    f"{chi2.ppf(0.95, ac_df):.2f}",
                    f"{largest_residual:.6f}",
                    f"{angle_change:.6f}",
                    f"{state_change:.6f}",
                ))

    write_latex_table(
        os.path.join(output_dir, "attack_test_statistics.tex"),
        "AC bad-data detection statistics for the three attack constructions.",
        "tab:attack-test-statistics",
        [
            "Data set",
            "Attack",
            "$\\|c\\|$",
            "$J$",
            "Threshold",
            "Max. norm. residual",
            "Bus 2 angle change",
            "State change",
        ],
        attack_table_rows,
    )
    write_latex_table(
        os.path.join(output_dir, "dc_attack_test_statistics.tex"),
        "DC-estimator statistics under the DC-designed attack.",
        "tab:dc-attack-test-statistics",
        [
            "Data set",
            "$\\|c\\|$",
            "Baseline $J$",
            "Attacked $J$",
            "Threshold",
            "Baseline max. norm. residual",
            "Attacked max. norm. residual",
            "Bus 2 angle change",
            "State change",
        ],
        dc_attack_table_rows,
    )

    # --- Q4: false-alarm study ----------------------------------------------
    all_samples = {}
    false_alarm_table_rows = []
    for sigma in NOISE_LEVELS:
        ac_statistics = []
        dc_statistics = []
        non_convergent = 0

        for _ in range(draws):
            noise_ac = sigma * rng.standard_normal(ac_true.size)
            measurements_ac = ac_true + noise_ac
            noise_dc = make_noise_for_dc(
                noise_ac, injection_buses.size, net["nb"], n)
            measurements_dc = dc_true + noise_dc

            try:
                estimate_ac_state = estimate_ac(
                    net,
                    measurements_ac,
                    initial_ac_state,
                    injection_buses,
                    zero_buses,
                    sigma,
                    admittance=admittance,
                )
            except RuntimeError:
                non_convergent += 1
                continue

            ac_jacobian = numerical_jacobian(ac_model, estimate_ac_state)
            ac_constraints = numerical_jacobian(
                ac_zero_injections, estimate_ac_state)
            ac_statistics.append(residual_statistics(
                measurements_ac,
                ac_model(estimate_ac_state),
                ac_jacobian,
                sigma,
                ac_constraints,
            )[0])

            estimate_dc_state = estimate_dc(
                dc_matrix,
                measurements_dc,
                dc_zero_constraints,
                sigma,
            )
            dc_statistics.append(residual_statistics(
                measurements_dc,
                dc_matrix @ estimate_dc_state,
                dc_matrix,
                sigma,
                dc_zero_constraints,
            )[0])

        all_samples[sigma] = (ac_statistics, dc_statistics)
        print(f"\nfalse-alarm study sigma={sigma:.2f}: "
              f"{len(ac_statistics)} successful draws, "
              f"{non_convergent} non-convergent")
        print(f"AC mean={np.mean(ac_statistics):.2f}, "
              f"variance={np.var(ac_statistics):.2f}, df={ac_df}, "
              f"false alarms={np.mean(np.asarray(ac_statistics) > chi2.ppf(.95, ac_df)):.4f}")
        print(f"DC mean={np.mean(dc_statistics):.2f}, "
              f"variance={np.var(dc_statistics):.2f}, df={dc_df}, "
              f"false alarms={np.mean(np.asarray(dc_statistics) > chi2.ppf(.95, dc_df)):.4f}")
        false_alarm_table_rows.append((
            f"{sigma:.2f}",
            f"{np.mean(ac_statistics):.2f}",
            f"{np.var(ac_statistics):.2f}",
            str(ac_df),
            f"{np.mean(np.asarray(ac_statistics) > chi2.ppf(.95, ac_df)):.4f}",
            f"{np.mean(dc_statistics):.2f}",
            f"{np.var(dc_statistics):.2f}",
            str(dc_df),
            f"{np.mean(np.asarray(dc_statistics) > chi2.ppf(.95, dc_df)):.4f}",
        ))

    write_latex_table(
        os.path.join(output_dir, "false_alarm_test_statistics.tex"),
        "False-alarm study for the AC and DC test statistics.",
        "tab:false-alarm-test-statistics",
        [
            "$\\sigma$",
            "AC mean",
            "AC variance",
            "AC df",
            "AC false-alarm rate",
            "DC mean",
            "DC variance",
            "DC df",
            "DC false-alarm rate",
        ],
        false_alarm_table_rows,
    )

    # --- Save Q-Q data and plot ---------------------------------------------
    ac_statistics, dc_statistics = all_samples[NOISE_LEVELS[0]]
    with open(
            os.path.join(output_dir, "qq_data.csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["ac_j", "dc_j"])
        for ac_value, dc_value in zip(ac_statistics, dc_statistics):
            writer.writerow([ac_value, dc_value])

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from scipy.stats import probplot

        figure, axes = plt.subplots(1, 2, figsize=(10, 4))
        probplot(ac_statistics, dist=chi2(df=ac_df), plot=axes[0])
        probplot(dc_statistics, dist=chi2(df=dc_df), plot=axes[1])
        axes[0].set_title(f"AC test statistic Q-Q (df={ac_df})")
        axes[1].set_title(f"DC test statistic Q-Q (df={dc_df})")
        axes[0].set_xlabel(r"Theoretical $\chi^2$ quantiles")
        axes[1].set_xlabel(r"Theoretical $\chi^2$ quantiles")
        axes[0].set_ylabel(r"Observed $J_{\mathrm{AC}}$ quantiles")
        axes[1].set_ylabel(r"Observed $J_{\mathrm{DC}}$ quantiles")
        figure.tight_layout()
        figure.savefig(
            os.path.join(output_dir, "qq-test-statistics.png"), dpi=150)
        plt.close(figure)

        figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
        attack_colors = {
            "DC-designed": "tab:blue",
            "AC-Jacobian": "tab:orange",
            "nonlinear AC": "tab:green",
        }
        ac_threshold = chi2.ppf(0.95, ac_df)

        panel_names = (
            ("noise", "With measurement noise"),
            ("no_noise", "Without measurement noise"),
        )

        for axis, (data_name, panel_title) in zip(axes, panel_names):
            for attack_name, color in attack_colors.items():
                values = attack_plot_data.get((data_name, attack_name))
                if values is None or not values["magnitude"]:
                    continue
                axis.plot(
                    values["magnitude"],
                    np.maximum(values["statistic"], 1e-3),
                    "o-",
                    linewidth=1.8,
                    markersize=5,
                    color=color,
                    label=attack_name,
                )

            axis.axhline(
                ac_threshold,
                color="black",
                linestyle="--",
                linewidth=1.5,
                label=f"95% threshold ($J_{{0.95}}={ac_threshold:.0f}$)",
            )
            axis.set_xscale("log")
            axis.set_yscale("log")
            axis.set_xlabel(r"Attack magnitude $\|c\|$")
            axis.set_ylabel(r"AC test statistic $J$")
            axis.set_title(panel_title)
            axis.grid(True, which="major", linestyle="-", alpha=0.25)
            axis.grid(True, which="minor", linestyle=":", alpha=0.12)

            axis.annotate(
                f"Detection threshold J = {ac_threshold:.0f}",
                xy=(1.0, ac_threshold),
                xycoords="data",
                xytext=(0.97, 0.91),
                textcoords="axes fraction",
                ha="right",
                va="top",
                fontsize=9,
                color="0.25",
                bbox=dict(
                    boxstyle="round,pad=0.25",
                    facecolor="white",
                    edgecolor="0.75",
                    alpha=0.9,
                ),
            )

        handles, labels = axes[0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.02),
            ncol=4,
            frameon=False,
        )
        figure.suptitle(
            "AC bad-data detection statistic for the three attack constructions")
        figure.tight_layout(rect=(0, 0.12, 1, 0.88))
        figure.savefig(
            os.path.join(output_dir, "attack-sweep.png"), dpi=150)
        figure.savefig(
            os.path.join(output_dir, "ac-test-statistic-sweep.png"), dpi=300)
        plt.close(figure)
    except ImportError:
        print("matplotlib unavailable; CSV and LaTeX data remain available")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=2000)
    arguments = parser.parse_args()
    main(arguments.draws)
