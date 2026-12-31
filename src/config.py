"""Experiment parameters (all quantities are in the model's abstract units)."""

from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"  # output folder of tables and figures (not specified in the paper)

# Model parameters (Table 1)
RHO = 0.05  # discount rate, 1/time (Table 1)
CHI = 2.0  # basis mean-reversion speed, 1/time (Table 1; also written kappa in eqs. (20)-(25))
M = 0.01  # uncrowded long-run basis level, price (Table 1)
C_BASIS = 0.02  # basis volatility c, price/sqrt(time) (Table 1)
Q = 1.0  # funding-rate coefficient, 1/time (Table 1)
R = 0.04  # staking yield, price/time per unit (Table 1)
MU = 1e-4  # permanent impact coefficient, price per unit traded (Table 1)
LAMBDA = 5e-4  # temporary impact coefficient (Table 1)
PHI = 0.1  # tracking penalty coefficient (Table 1)
BETA = 5e-5  # crowding coefficient, price per unit of position (Table 1)
NU = 1.0  # natural drift of the target position, units/time (Table 1)
DELTA = 0.5  # flow-feedback sensitivity of the target to the basis (Table 1)
SIGMA = 5.0  # target-position volatility, units/sqrt(time) (Table 1)
ETA = 0.0  # correlation between the Brownian motions W and B (Table 1)

# Experiment 1: coefficient system
RESIDUAL_TOL = 1e-10  # max absolute residual of the coefficient equations (not specified in the paper)
SOLVER_XTOL = 1e-14  # relative step tolerance of the Newton-type solver (not specified in the paper)
HJB_CHECK_POINTS = 1000  # random states at which the reduced HJB (8) is evaluated (not specified in the paper)
HJB_CHECK_RANGE_D = 0.1  # half-width of the sampled basis values, price (not specified in the paper)
HJB_CHECK_RANGE_N = 200.0  # half-width of the sampled positions and targets, units (not specified in the paper)
MULTISTART_COUNT = 1500  # random initial guesses used to enumerate real roots (not specified in the paper)
MULTISTART_SCALES = (0.01, 0.1, 1.0, 10.0, 100.0)  # std devs of the random guesses (not specified in the paper)
SEED_MULTISTART = 0  # random seed of the initial guesses (not specified in the paper)

# Experiment 2: closed-loop simulation (Section 5)
D0 = 0.01  # initial basis, price (Section 5)
N0 = 90.0  # initial position, units (Section 5)
Z0 = 100.0  # initial target position, units (Section 5)
X0 = 0.0  # initial net wealth, price (Section 5)
T_HORIZON = 1.0  # simulation horizon, time (Section 5)
DT = 1e-3  # Euler-Maruyama time step, time (Section 5)
N_REPLICATIONS = 100  # independent replications of the terminal P&L (Section 5)
ETH_PRICE = 1.0  # fixed ETH price S used to normalise the P&L (Section 5)
SEED_SAMPLE_PATH = 42  # seed of the single sample path (not specified in the paper)
SEED_REPLICATIONS = 2026  # seed of the replications (not specified in the paper)
N_REPLICATIONS_LARGE = 100_000  # paths of the supplementary large-sample check (not specified in the paper)
SEED_LARGE = 7  # seed of the large-sample check (not specified in the paper)
GAP_THRESHOLD = 1.0  # |N - Z| below which the initial gap counts as closed, units (not specified in the paper)

# Experiment 3: stationary distribution (Section 5.1)
ELLIPSE_LEVELS = (1.0, 2.0, 3.0)  # Mahalanobis radii of the probability ellipses (Figure 2)

# Feedback coefficients as printed, rounded to two decimals (Section 5)
GAMMA_N_PAPER = -14.11
GAMMA_D_PAPER = 185.90
GAMMA_Z_PAPER = 14.11
GAMMA_0_PAPER = 2.67

# Comparison with the paper
REPRODUCED_TOL = 0.10  # max relative difference counted as reproduced (not specified in the paper)
MATERIAL_TOL = 0.50  # relative difference above which a value is not reproduced (not specified in the paper)
