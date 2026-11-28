"""Write the AC estimator's attack-construction sweep to one CSV."""

import argparse

from _bootstrap import PROJECT_ROOT
from gridstate.config import AC_ATTACK_RESULT, RANDOM_SEED
from gridstate.experiments import build_context, run_ac_attack_sweep
from gridstate.outputs import write_csv

FIELDS = [
    "dataset",
    "seed",
    "sigma_pu",
    "estimator",
    "attack",
    "attack_magnitude_rad",
    "test_statistic",
    "threshold_95",
    "largest_normalized_residual",
    "bus2_angle_change_rad",
    "state_change_norm",
    "iterations",
    "residual_norm",
    "status",
    "error",
]


def main() -> None:
    """Parse options and write the AC test-statistic attack sweep."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", default=str(AC_ATTACK_RESULT))
    arguments = parser.parse_args()

    rows = run_ac_attack_sweep(build_context(), seed=arguments.seed)
    output = PROJECT_ROOT / arguments.output
    write_csv(output, rows, FIELDS)
    failed = sum(row["status"] != "converged" for row in rows)
    print(
        f"Wrote AC attack sweep to {output}; " f"{failed} attack cases did not converge"
    )


if __name__ == "__main__":
    main()
