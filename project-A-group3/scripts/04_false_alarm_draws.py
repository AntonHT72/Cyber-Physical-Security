"""Write paired Monte Carlo test-statistic draws to one CSV."""

import argparse

from _bootstrap import PROJECT_ROOT
from gridstate.config import (
    DEFAULT_MONTE_CARLO_DRAWS,
    FALSE_ALARM_DRAWS_RESULT,
    RANDOM_SEED,
)
from gridstate.experiments import run_false_alarm_draws
from gridstate.outputs import write_csv

FIELDS = [
    "seed",
    "sigma_pu",
    "draw",
    "ac_degrees_freedom",
    "dc_degrees_freedom",
    "ac_test_statistic",
    "ac_iterations",
    "ac_residual_norm",
    "ac_status",
    "ac_error",
    "dc_test_statistic",
    "dc_iterations",
    "dc_residual_norm",
]


def main() -> None:
    """Parse draw options and write individual AC/DC Monte Carlo statistics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draws",
        type=int,
        default=DEFAULT_MONTE_CARLO_DRAWS,
        help="independent draws at each configured noise level",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", default=str(FALSE_ALARM_DRAWS_RESULT))
    arguments = parser.parse_args()

    rows = run_false_alarm_draws(arguments.draws, seed=arguments.seed)
    output = PROJECT_ROOT / arguments.output
    write_csv(output, rows, FIELDS)
    failures = sum(row["ac_status"] != "converged" for row in rows)
    print(
        f"Wrote {len(rows)} draw records to {output}; "
        f"{failures} AC runs did not converge"
    )


if __name__ == "__main__":
    main()
