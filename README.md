# Project A — Attacks on AC state estimation

Start with `project-A-acse.pdf`. `code-guidelines.pdf` describes the repository
the brief requires.

## Implementations in this repository

The repository includes two versions of the AC state estimation on the IEEE 57-bus system 
    - the original combined implementation based on the Lecture 7 exercise code
    - the refactored implementation to match the project guidelines - refactored with the help of copilot and ChatGPT

both implementations are in Python, and they share the same underlying logic and functionality, and gives the same results. the original version is kept in the repository as it is the code used during the project, and best reflect the work done by the group. The refactored implementation is organized into a package and separate experiment scripts, making it easier to maintain and extend. but can be harder to read and understand,





| Version | Location | Purpose |
|---|---|---|
| Original, combined implementation | `project-A/code/supporting-code/python/` | The single-file simulation (`ac_dc_simulation.py`) and its shared helper module (`common.py`), with outputs from earlier runs. |
| Refactored implementation | `project-A-group3/` | The project-guideline structure, reusable `src/gridstate/` package, numbered experiment scripts, documentation, tests, and reproducible outputs. |

For running instructions, start with the [original-code README](project-A/code/supporting-code/python/README.md) or the [refactored-project README](project-A-group3/README.md), depending on which version you want. Use the refactored version as the primary, organized project; keep the original version as a separately identified reference. Do not mix their generated outputs: the original writes into timestamped folders under its own `results/`, while the refactored version writes to its own `results/` and `figures/`.

## Contents

| Path | What it is |
|---|---|
| `project-A-acse.pdf` | assignment brief: questions, simulation requirement, assessment |
| `code-guidelines.pdf` | ten rules for the repository and the code |
| `papers/` | the four assigned papers, named by the citation key used in the brief |
| `data/case57.m` | MATPOWER case for the IEEE 57-bus system |
| `code/supporting-code/` | the Lecture 7 exercise code, as a starting point |

## Which paper serves which question

| Key | Paper | Questions |
|---|---|---|
| P0 | Liang, Zhao, Luo, Weller and Dong (2017), review of false data injection attacks | Q2, Q3, Q5, Q6 |
| A1 | Hug and Giampapa (2012), vulnerability of AC state estimation | Q2, Q3, Q4, Q5 |
| A2 | Mohanadhas, Sarma and Mortensen (2016), state estimation at ERCOT | Q1 |
| A3 | Cooper, Bretas and Meyn (2023), anomaly detection in state estimation | Q3, Q6 |

## Course starter code and group implementation

`code/supporting-code/` contains the supplied Lecture 7 material: DC state
estimation on the IEEE 14-bus system, in Julia with JuliaGrid (Julia 1.10) and
in a Python mirror. The group's completed IEEE 57-bus AC/DC study is in the two
implementation folders listed above. The original implementation is the
combined script; the refactored implementation reorganizes that study into a
package and separate experiment scripts.

`data/case57.m` is the supplied network case. MATPOWER's `caseformat` documents
its fields if you need to parse the file yourself.

## Requirements

The original combined Python implementation uses Python 3 with NumPy and SciPy.
The refactored implementation uses Python 3.11.11 with pinned dependencies;
its README and `project-A-group3/environment/` contain setup instructions. The
brief also allows Python with pandapower. The course Python mirror is NumPy and
SciPy based, so that route means building the estimator against pandapower's
own interface.

## Hand-in and dates

| | |
|---|---|
| Presentations | Monday 30 November, 08:00–12:00, in class |
| Report and repository | Monday 30 November, 23:59, no late submission |
| Oral exam on the course material | Monday 7 December; hours and slots announced separately |

The report goes to DTU Learn as a PDF named `<project>-group<N>-report.pdf`. The
repository is private on GitHub, with `@licioromao` added as collaborator and the
submitted version tagged `v1.0`; a zip on DTU Learn is accepted if GitHub is not
workable for your group.

The journal PDFs in `papers/` are licensed to DTU. Use them inside the course and
do not redistribute them.

Questions: Licio Romao, `licio@dtu.dk`.
