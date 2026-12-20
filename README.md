# Crowd-to-Crash

**Python models of trader crowding and endogenous liquidity.**

This research prototype studies how interactions between traders can affect inventory distributions and market liquidity. It starts with a linear-quadratic mean-field model and extends to grid-based, liquidity-feedback, and heterogeneous-population formulations.

The baseline provides a solvable reference case. It does not by itself demonstrate a market crash or a profitable trading strategy.

## Read the research

- [Research paper](final_paper_cash.pdf)
- [Additional paper draft](crowd_to_crash/crowd_to_crash_paper_draft.pdf)

## Code map

| Module | Purpose |
| --- | --- |
| [`baseline.py`](crowd_to_crash/baseline.py) | Linear-quadratic baseline and forward-backward fixed point |
| [`grid_solver.py`](crowd_to_crash/grid_solver.py) | Grid-based HJB/Fokker–Planck solver |
| [`liquidity_model.py`](crowd_to_crash/liquidity_model.py) | Aggregate flow and endogenous liquidity feedback |
| [`heterogeneous_model.py`](crowd_to_crash/heterogeneous_model.py) | Heterogeneous trader populations |
| [`calibration.py`](crowd_to_crash/calibration.py) | Calibration interface |

## Run the baseline

From the repository root, using Python 3.11 or newer:

```bash
python3 -m crowd_to_crash.baseline --output results/baseline.csv
```

The baseline uses the Python standard library. It writes a CSV and prints a summary. The public checkout places the package directly at the repository root; no editable install or `PYTHONPATH=src` setting is needed for this command.

## Research question

How do interaction strength, trader heterogeneity, and liquidity-sensitive price impact change a market from smooth adjustment to synchronized trading?

## Validation and limits

Numerical results need checks for convergence, probability mass, non-negativity, and grid sensitivity against the solvable baseline. A standalone test suite and reproducible empirical dataset are not included in the current public tree. Calibration code alone does not establish empirical validation.

The repository currently contains source modules and two research PDFs. This README links to those checked-in files; implementation details and assumptions should be read alongside the source and paper.
