"""Write the paired AC/DC baseline bad-data statistics to one CSV."""

import argparse
from pathlib import Path

from _bootstrap import PROJECT_ROOT
from gridstate.config import BASELINE_RESULT, RANDOM_SEED
from gridstate.experiments import build_context, run_baseline
from gridstate.outputs import write_csv

FIELDS = [
    "seed",
    "sigma_pu",
    "ac_measurement_count",
    "dc_measurement_count",
    "ac_degrees_freedom",
    "dc_degrees_freedom",
    "estimator",
    "test_statistic",
    "threshold_95",
    "largest_normalized_residual",
    "iterations",
    "residual_norm",
    "status",
]


def main() -> None:
    """Parse options, run one shared-noise baseline and write its CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--output", default=str(BASELINE_RESULT))
    arguments = parser.parse_args()

    rows = run_baseline(build_context(), seed=arguments.seed)
    output = Path(arguments.output)
    if not output.is_absolute():
        output = PROJECT_ROOT / output
    write_csv(output, rows, FIELDS)
    print(f"Wrote paired baseline statistics to {output}")


if __name__ == "__main__":
    main()
