# Guide for coding agents and contributors

## What this repository implements

Numerical results of M. Lorig, *Optimal Minting and Redemption of the Ethena Yield-Bearing
Stablecoin*, arXiv:2612.11941v2 (2026): the solution of the quadratic value-function
coefficients, the simulation of Figure 1 and the stationary analysis of Figure 2.

## Layout

- `src/config.py`: all parameters.
- `src/model.py`: parameters, feedback rule, drift matrix, value function, reduced HJB (8).
- `src/coefficients.py`: coefficient equations (13)-(28) and solvers.
- `src/simulation.py`: Euler-Maruyama simulation of the closed loop.
- `src/stationary.py`: equilibrium, Lyapunov equation, ellipses.
- `src/evaluation.py`, `src/plots.py`: comparison tables and figures.
- `data/generate_synthetic.py`: correlated Brownian increments.
- `exp/exp1.py`, `exp/exp2.py`, `exp/exp3.py`: experiment scripts.
- `tests/`: unit tests and end-to-end runs of the experiments.
- `results/`: summary tables, figures and `RESULTS.md`.

## Commands (from the repository root)

```bash
pip install -r requirements.txt           # setup
python -m pytest                          # all tests
python -m pytest -m "not market_data"     # same set: no test needs market data
python -m exp.exp1                        # full paper configuration
python -m exp.exp2                        # full paper configuration
python -m exp.exp3                        # full paper configuration
bash reproduce.sh                         # everything above
```

## Conventions

- Parameters only in `src/config.py`, each with its meaning and source.
- Data only through `data/`; no market data or API keys are needed. Any future key belongs
  in an uncommitted `.env`.
- `alpha` is always the array `(alpha_1, ..., alpha_10)`; deviation vectors are ordered
  `(N, D, Z)`.
- The `nd_equation="hjb"` form of eq. (18) is the default; `"printed"` is kept for comparison
  (see `results/RESULTS.md`).
- Tests use pytest on small synthetic inputs and run the real code paths.
- After a rerun the experiment commands overwrite the files in `results/`; the numbers and
  verdicts in `results/RESULTS.md` must be checked against the new files and updated by hand.
