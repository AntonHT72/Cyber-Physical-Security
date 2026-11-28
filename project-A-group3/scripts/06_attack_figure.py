"""Plot AC test statistics against attack magnitude to one PNG."""

import argparse

from _bootstrap import PROJECT_ROOT
from gridstate.config import AC_ATTACK_RESULT, ATTACK_FIGURE
from gridstate.outputs import read_csv


def main() -> None:
    """Read AC attack statistics and write the two-panel sweep figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default=str(AC_ATTACK_RESULT))
    parser.add_argument("--output", default=str(ATTACK_FIGURE))
    arguments = parser.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = read_csv(PROJECT_ROOT / arguments.input)
    output = PROJECT_ROOT / arguments.output
    colors = {
        "DC-designed": "tab:blue",
        "AC-Jacobian": "tab:orange",
        "nonlinear AC": "tab:green",
    }
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)

    for axis, (dataset, title) in zip(
        axes,
        (
            ("with_noise", "With measurement noise"),
            ("without_noise", "Without measurement noise"),
        ),
    ):
        subset = [
            row
            for row in rows
            if row["dataset"] == dataset and row["status"] == "converged"
        ]
        threshold = float(subset[0]["threshold_95"])
        for attack, color in colors.items():
            attack_rows = sorted(
                (row for row in subset if row["attack"] == attack),
                key=lambda row: float(row["attack_magnitude_rad"]),
            )
            if not attack_rows:
                continue
            axis.plot(
                [float(row["attack_magnitude_rad"]) for row in attack_rows],
                [max(float(row["test_statistic"]), 1e-12) for row in attack_rows],
                "o-",
                color=color,
                label=attack,
            )
        axis.axhline(
            threshold,
            color="black",
            linestyle="--",
            label=f"95% threshold ({threshold:.0f})",
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_title(title)
        axis.set_xlabel(r"Attack magnitude $\|c\|$ (rad)")
        axis.set_ylabel("AC test statistic J (dimensionless)")
        axis.grid(True, which="major", alpha=0.3)
        axis.grid(True, which="minor", linestyle=":", alpha=0.15)

    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    figure.suptitle("AC bad-data detection under three attack constructions")
    figure.tight_layout(rect=(0, 0.12, 1, 0.92))
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Wrote AC attack figure to {output}")


if __name__ == "__main__":
    main()
