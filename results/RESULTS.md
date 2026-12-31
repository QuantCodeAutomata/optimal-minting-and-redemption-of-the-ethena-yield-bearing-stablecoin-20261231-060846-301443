# Results

Replication of Matthew Lorig, *Optimal Minting and Redemption of the Ethena Yield-Bearing
Stablecoin*, arXiv:2612.11941v2, 2026 (<https://arxiv.org/abs/2612.11941>).

No market data is used: the inputs are the parameters of Table 1, and the Brownian increments
are pseudo-random numbers. All experiments run in the paper's configuration.

**Verdicts.** *Reproduced*: equal to the paper's number within its printed rounding, or within
10% with the same sign. *Not reproduced*: opposite sign or more than 50% away. *Partially
reproduced*: otherwise.

## Numerical Solution of the Coupled HJB Coefficient System and Optimal Feedback Coefficients

The ten equations (13)-(28) are solved jointly by a Newton-type method (Powell hybrid), with
eq. (18) in the form implied by the HJB (8) (see the first deviation below).

| Quantity | Paper | Computed | Verdict |
|---|---|---|---|
| gamma_N | -14.11 | -14.1113 | reproduced |
| gamma_D | 185.90 | 185.9027 | reproduced |
| gamma_Z | 14.11 | 14.1136 | reproduced |
| gamma_0 | 2.67 | 2.6730 | reproduced |
| gamma_N + gamma_Z | 0.002 | 0.00231 | reproduced |

Source: `exp1_comparison.csv`.

| Coefficient | Table 1 parameters | delta = 0 control case |
|---|---|---|
| alpha_1 | -0.007096 | -0.007096 |
| alpha_2 | 0.186788 | 0.186318 |
| alpha_3 | 0.014241 | 0.014241 |
| alpha_4 | 0.002791 | 0.002769 |
| alpha_5 | 4.424166 | 4.246751 |
| alpha_6 | 1.275942 | 1.276891 |
| alpha_7 | 1.180908 | 0.947667 |
| alpha_8 | -0.008070 | -0.008071 |
| alpha_9 | 0.942075 | 0.942716 |
| alpha_10 | 15.385555 | 15.303210 |

Source: `exp1_alpha.csv`. The paper does not report the alpha values.

Checks (`exp1_checks.csv`):

- gamma_N < 0, gamma_D > 0, gamma_Z > 0 and alpha_1 < 0 all hold.
- The largest absolute residual of the ten equations is 3.1e-16, and the largest relative
  residual of the reduced HJB (8) at random states is 1.3e-14.
- The reduced scheme of Remark 3 agrees with the joint solver to 1.1e-12.
- For delta = 0 the hierarchical cascade agrees with the joint solver to 1.6e-12.
- The admissible root of the alpha_8 quadratic is -0.00807; the other is 7.66e6 and diverges
  as delta goes to 0.

The multistart search (`exp1_real_solutions.csv`) finds two real solutions of this system, of
which exactly one has alpha_1 < 0 and a stable closed loop. It reproduces the paper's
coefficients.

## Monte Carlo Simulation of the Optimal Closed-Loop State Paths and Normalized P&L (Figure 1)

Euler-Maruyama with dt = 0.001 on [0, 1], initial state (0.01, 90, 100, 0), S = 1, solved
feedback coefficients, 100 replications. Figure: `exp2_figure1.png`.

| Quantity | Paper | Computed | Verdict |
|---|---|---|---|
| mean of X_T/(S N_T), 100 replications | 0.046 | 0.0463 | reproduced |
| std of X_T/(S N_T), 100 replications | 0.008 | 0.0084 | reproduced |
| share of positive X_T/(S N_T) | 1.00 | 1.00 | reproduced |
| crowded level m - beta N (time average) | 0.0055 | 0.0050 | reproduced |
| mu gamma_D | 0.019 | 0.0186 | reproduced |
| X_T/(S N_T) of the single sample path | 0.045 | 0.0509 | partially reproduced |

Source: `exp2_comparison.csv`. The single path depends on the random draw, which the paper does
not specify; its value lies within one reported standard deviation of the reported mean.

Sensitivity of the terminal P&L (`exp2_terminal_pnl.csv`):

| Coefficients | Paths | Mean | Std | Share positive |
|---|---|---|---|---|
| solved | 100 | 0.04633 | 0.00837 | 1.00 |
| rounded as printed | 100 | 0.04635 | 0.00837 | 1.00 |
| solved | 100,000 | 0.04601 | 0.00804 | 1.00 |

Qualitative statements of Section 5 (`exp2_behaviour.csv`, over the 100 replications):

| Statement | Computed | Verdict |
|---|---|---|
| Controlled and uncontrolled basis nearly indistinguishable | mean absolute gap 0.00047, maximum 0.0011; std of the basis at T 0.0094 | reproduced |
| Initial gap of ten units eliminated rapidly | median time until the gap is below one unit: 0.13 (sample path: 0.16) | reproduced |
| Position tracks the target closely | RMS of N - Z over [0.5, 1]: 1.01 units; std of Z at T: 5.4 units | reproduced |
| P&L drifts upward | mean normalised P&L rises over every tenth of the horizon | reproduced |

## Stationary Distribution of the Closed-Loop System via Lyapunov Equation and Equilibrium Analysis (Figure 2)

Equilibrium (eqs. (30)-(31)), eigenvalues of the drift matrix and the Lyapunov equation (32),
using the solved coefficients. Figure: `exp3_figure2.png`.

| Quantity | Paper | Computed | Verdict |
|---|---|---|---|
| D* | -2 | -2.000 | reproduced |
| N* | 40200 | 40200 | reproduced |
| eigenvalue 1 of A | -14.13 | -14.131 | reproduced |
| eigenvalue 2 of A | -2.00 | -1.998 | reproduced |
| eigenvalue 3 of A | -2.5e-5 | -2.499e-5 | reproduced |
| slow time scale | 4e4 | 40020 | reproduced |
| sigma_N | 706.93 | 706.93 | reproduced |
| sigma_D | 0.0367 | 0.03673 | reproduced |
| sigma_Z | 707.28 | 707.28 | reproduced |
| Corr(N,D) | -0.962 | -0.9622 | reproduced |
| Corr(D,Z) | -0.962 | -0.9623 | reproduced |
| Corr(N,Z) | 0.9999991 | 0.9999991 | reproduced |
| sigma_E | 1.01 | 1.0115 | reproduced |
| Corr(E,D) | 0.36 | 0.365 | reproduced |
| sigma_N / sigma_E | 7e2 | 699 | reproduced |
| beta sigma_N | 0.035 | 0.0353 | reproduced |

Source: `exp3_comparison.csv`. The computed Z* is 40219.6, so E* = N* - Z* = -19.57; the paper
gives no number for either (`exp3_coefficient_precision.csv`).

The three panels show the orientations of Figure 2 (negative dependence for (N, D) and (D, Z),
positive for (E, D)); verdict: reproduced. The 3-sigma half-widths are 2121 in N, 0.110 in D,
2122 in Z and 3.03 in E (`exp3_ellipses.csv`), in line with the axis ranges of Figure 2
(about 2000 in N and Z, 0.10 in D and 3 in E). The (N, Z) marginal is close to singular and is
replaced by the (E, D) panel, as in the paper.

**Precision of the coefficients.** With the gains rounded as printed, sigma_E becomes 1.057,
Corr(E,D) 0.454 and E* -26.16 (`exp3_coefficient_precision.csv`), while sigma_N, sigma_D and
sigma_Z barely change. The tracking-error statistics depend on the small difference
gamma_N + gamma_Z, so they require the unrounded solution.

## Deviations from the paper

- **Equation (18).** As typeset, the right-hand side contains
  [mu(1 - alpha_2) + 2 alpha_1]/(2 lambda) alone. Substituting the ansatz (9)-(10) into the HJB
  (8) gives this term multiplied by (alpha_2 - 2 mu alpha_5), and the latter form is used. It
  yields the coefficients reported in Section 5. None of the real solutions found for the
  typeset form does: they have gamma_D between -33919 and 6731 and leave a relative HJB
  residual close to one (`exp1_real_solutions.csv`).
- **Numerical settings** not specified in the paper: solver tolerances, initial guess (the
  delta = 0 solution), random seeds and the number of random starts. See `src/config.py`.
- **Root selection** for alpha_8 (Remark 3): the root that stays finite as delta goes to 0.
- **Coefficients in the simulation and stationary analysis:** the solved values at full
  precision are used; the paper does not specify which precision it used.
- **Supplementary checks** not in the paper: the enumeration of real solutions, the run with
  100,000 paths and the runs with rounded coefficients.

## Not reproduced

- The particular sample path of Figure 1 (point values of D, N, Z and P&L over time): the paper
  does not specify the random seed or the draws.
