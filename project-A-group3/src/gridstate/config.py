"""Central parameters and project paths for the simulations."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CASE_FILE = PROJECT_ROOT / "data" / "case57.m"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
BASELINE_RESULT = RESULTS_DIR / "baseline.csv"
DC_ATTACK_RESULT = RESULTS_DIR / "dc_attack.csv"
AC_ATTACK_RESULT = RESULTS_DIR / "ac_attack_sweep.csv"
FALSE_ALARM_DRAWS_RESULT = RESULTS_DIR / "false_alarm_draws.csv"
FALSE_ALARM_SUMMARY_RESULT = RESULTS_DIR / "false_alarm_summary.csv"
ATTACK_FIGURE = FIGURES_DIR / "ac-test-statistic-sweep.png"
QQ_FIGURE = FIGURES_DIR / "test-statistic-qq.png"

RANDOM_SEED = 42
NOISE_LEVELS_PU = (0.01, 0.02, 0.05, 0.1)
ATTACK_MAGNITUDES_RAD = (
    1e-4,
    3.162277660168379e-4,
    1e-3,
    3.162277660168379e-3,
    1e-2,
    3.162277660168379e-2,
    1e-1,
    3.162277660168379e-1,
    1.0,
)
ATTACK_BUS_NUMBER = 2
ZERO_INJECTION_TOL_PU = 1e-8
DETECTION_PROBABILITY = 0.95
MAX_AC_ITERATIONS = 40
AC_UPDATE_TOL = 1e-9
POWER_FLOW_TOL_PU = 1e-7
JACOBIAN_STEP = 1e-6
DEFAULT_MONTE_CARLO_DRAWS = 2000
