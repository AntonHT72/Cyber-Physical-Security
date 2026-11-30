# Project A — Group 3

This project studies bad-data detection in AC and DC state estimation on the IEEE 57-bus system. It compares a DC-designed attack, an AC-Jacobian attack and a nonlinear AC attack, and measures their detection statistics as attack size changes.

This is the **refactored implementation** of the group's simulation. The
original combined Python version is preserved separately at
[`project-A/code/supporting-code/python`](../project-A/code/supporting-code/python/README.md).
The repository-level README explains why both versions are included and links
to the relevant instructions.

## Reproducible results

| Claim in the report | Script | Output |
|---|---|---|
| IEEE case dimensions, measurement counts and seeded baseline statistics | `scripts/01_baseline.py` | `results/baseline.csv` |
| DC-designed attack response in both estimators | `scripts/02_dc_attack.py` | `results/dc_attack.csv` |
| AC test-statistic attack sweep | `scripts/03_ac_attack_sweep.py` | `results/ac_attack_sweep.csv` |
| Monte Carlo samples at all four noise levels | `scripts/04_false_alarm_draws.py` | `results/false_alarm_draws.csv` |
| Monte Carlo means, variances, degrees of freedom and false-alarm rates | `scripts/05_false_alarm_summary.py` | `results/false_alarm_summary.csv` |
| AC attack-sweep figure | `scripts/06_attack_figure.py` | `figures/ac-test-statistic-sweep.png` |
| AC/DC Q–Q figure at sigma 0.01 p.u. | `scripts/07_qq_figure.py` | `figures/test-statistic-qq.png` |

Run these commands from this folder. Install the pinned Python 3.11.11 environment first with `python -m pip install -r environment/requirements-dev.txt`.

| Result | Command |
|---|---|
| Baseline CSV | `python scripts/01_baseline.py` |
| DC-attack CSV | `python scripts/02_dc_attack.py` |
| AC attack-sweep CSV | `python scripts/03_ac_attack_sweep.py` |
| Monte Carlo draws (full study: 2,000 draws per noise level) | `python scripts/04_false_alarm_draws.py --draws 2000` |
| Monte Carlo summary CSV | `python scripts/05_false_alarm_summary.py` |
| Attack-sweep figure | `python scripts/06_attack_figure.py` |
| Q–Q figure (requires at least two draws per noise level) | `python scripts/07_qq_figure.py` |
| Verify quoted values and outputs | `python tests/verify.py` |

All parameters are in `src/gridstate/config.py`: seed **42**, noise standard deviations **0.01, 0.02, 0.05 and 0.1 p.u.**, and nine attack magnitudes from **0.0001 to 1 rad**. The baseline uses the first seeded noise draw. The IEEE case is committed in `data/case57.m`, copied unchanged from the supplied course case at `project-A/data/case57.m`.

The full 2,000-draw Monte Carlo analysis has not been run, so Monte Carlo CSVs and the Q–Q figure are not included as final results. Generate them with the commands above before reporting false-alarm rates or distribution comparisons.

The committed baseline result reports **57 buses, 80 branches, 113 AC states, 518 AC measurements and 259 DC measurements**. For seed 42 at sigma 0.01 p.u., AC has J = **416.48085** (95% threshold **484.62636**); DC has J = **346.27533** (threshold **253.44445**). At attack magnitude 0.1 rad, the DC-designed attack gives AC J = **1543.69371**, above threshold, while the DC J is unchanged from its baseline. `tests/verify.py` checks these values and the dimensions against the generated CSVs. AC powers and voltage magnitudes are in p.u.; angles and attack magnitudes are in radians; bus numbers in outputs are 1-based.

**Environment:** Python 3.11.11, NumPy 2.1.3, SciPy 1.15.2 and Matplotlib 3.10.1 (pinned in `environment/requirements.txt`). Black 25.1.0 is pinned in `environment/requirements-dev.txt` for formatting.

**AI-use declaration:** GitHub Copilot, accessed through Copilot SDK in VS Code, helped organize and document the Python implementation and create verification scripts. The case-data dimensions, measurement counts, estimators, attack outputs, and seeded baseline were checked by executing the scripts and tests in this repository.
