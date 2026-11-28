"""Summarize Monte Carlo test-statistic draws to one CSV."""

import argparse

from _bootstrap import PROJECT_ROOT
from gridstate.config import (
    FALSE_ALARM_DRAWS_RESULT,
    FALSE_ALARM_SUMMARY_RESULT,
)
from gridstate.experiments import summarize_false_alarm_draws
from gridstate.outputs import read_csv, write_csv

FIELDS = [
    "sigma_pu",
    "draws",
    "ac_successful_draws",
    "ac_non_convergent_draws",
    "ac_degrees_freedom",
    "ac_mean",
    "ac_variance",
    "ac_false_alarm_rate",
    "dc_degrees_freedom",
    "dc_mean",
    "dc_variance",
    "dc_false_alarm_rate",
]


def main() -> None:
    """Read Monte Carlo samples and write summary statistics to one CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(FALSE_ALARM_DRAWS_RESULT))
    parser.add_argument("--output", default=str(FALSE_ALARM_SUMMARY_RESULT))
    arguments = parser.parse_args()
    input_path = PROJECT_ROOT / arguments.input
    output_path = PROJECT_ROOT / arguments.output

    summaries = summarize_false_alarm_draws(read_csv(input_path))
    write_csv(output_path, summaries, FIELDS)
    print(f"Wrote false-alarm summary to {output_path}")


if __name__ == "__main__":
    main()
