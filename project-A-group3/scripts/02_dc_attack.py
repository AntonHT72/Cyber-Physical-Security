"""Write AC/DC responses to the DC-designed attack to one CSV."""

import argparse

from _bootstrap import PROJECT_ROOT
from gridstate.config import DC_ATTACK_RESULT, RANDOM_SEED
from gridstate.experiments import build_context, run_dc_attack_comparison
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
    """Parse options and write AC/DC responses to the DC-designed attack."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", default=str(DC_ATTACK_RESULT))
    arguments = parser.parse_args()

    rows = run_dc_attack_comparison(build_context(), seed=arguments.seed)
    output = PROJECT_ROOT / arguments.output
    write_csv(output, rows, FIELDS)
    print(f"Wrote DC-attack comparison to {output}")


if __name__ == "__main__":
    main()
