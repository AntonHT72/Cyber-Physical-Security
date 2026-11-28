"""Plot the AC/DC Q-Q comparison at sigma=0.01 to one PNG."""

import argparse

from _bootstrap import PROJECT_ROOT
from gridstate.config import FALSE_ALARM_DRAWS_RESULT, NOISE_LEVELS_PU, QQ_FIGURE
from gridstate.outputs import read_csv


def main() -> None:
    """Read saved Monte Carlo draws and write the AC/DC Q-Q figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(FALSE_ALARM_DRAWS_RESULT))
    parser.add_argument("--output", default=str(QQ_FIGURE))
    arguments = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import chi2, probplot

    rows = [
        row
        for row in read_csv(PROJECT_ROOT / arguments.input)
        if float(row["sigma_pu"]) == NOISE_LEVELS_PU[0]
    ]
    ac_values = [
        float(row["ac_test_statistic"])
        for row in rows
        if row["ac_status"] == "converged"
    ]
    dc_values = [float(row["dc_test_statistic"]) for row in rows]
    if len(ac_values) < 2 or len(dc_values) < 2:
        raise ValueError("Q-Q plots require at least two draws per estimator")

    ac_df = int(rows[0]["ac_degrees_freedom"])
    dc_df = int(rows[0]["dc_degrees_freedom"])
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    probplot(ac_values, dist=chi2(df=ac_df), plot=axes[0])
    probplot(dc_values, dist=chi2(df=dc_df), plot=axes[1])
    axes[0].set_title(f"AC statistic (df={ac_df})")
    axes[1].set_title(f"DC statistic (df={dc_df})")
    axes[0].set_xlabel("Theoretical chi-square quantiles")
    axes[1].set_xlabel("Theoretical chi-square quantiles")
    for axis in axes:
        axis.set_ylabel("Observed test-statistic quantiles")
        axis.grid(True, alpha=0.25)
    figure.tight_layout()
    output = PROJECT_ROOT / arguments.output
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote Q-Q figure to {output}")


if __name__ == "__main__":
    main()
