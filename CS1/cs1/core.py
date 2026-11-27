"""
CS1 core computations: consecutive reaction A -> B -> C with a CORRECTLY
specified model (manuscript Section 3.2).

THE SITUATION IN ONE PARAGRAPH
------------------------------
B is the desired intermediate of A -> B -> C in an isothermal batch reactor.
Both steps follow first-order Arrhenius kinetics with four parameters, and the
model is right.  The reactor is operated at a fixed temperature T_op, and the
decision is the batch time tau that maximizes the yield of B.  The question of
the case study: which four experiments (temperature, batch time) should be run
so that this decision comes out best?  The D-optimal design, which makes all
four parameters as precise as possible, is compared with the decision-optimal
design, which minimizes the expected regret.

This is the simplest case of the manuscript and the best place to start
reading: every quantity is available in closed form, so no optimizer and no
finite-difference step is needed for the main results, and each formula can be
checked against a numerical evaluation (function self_checks).

HOW THIS FILE IS ORGANIZED (top to bottom, the order of Section 2 and Algorithm 1)
----------------------------------------------------------------------------------
  1. Parameters                          Table 1, column "Correct model"
  2. Reaction model                      Eq. (26)
  3. Decision problem and regret         Eqs. (1), (2), (27)
  4. Decision information matrix G_dec   Eqs. (3), (4), (6); Algorithm 1, steps 2-5
  5. The same by the re-solve route      Eqs. (9), (10), (11)
  6. Sensitivities, Fisher information
  7. Design criteria and design search   Eq. (8); Algorithm 1, step 6
  8. One simulated data set and its fit  Table 2; Algorithm 1, step 7
  9. Expected regret and Monte Carlo     Eq. (7); Figure 2
 10. Self-checks of the closed forms

NOTATION (code name -> manuscript symbol)
-----------------------------------------
  theta = [log A1, E1, log A2, E2]   parameter vector (E in kJ/mol)
  tau                                batch time [min]: the decision u
  design                             list of conditions (T [K], tau [min]): xi
  I                                  Fisher information I(xi, theta), one replicate
  H, B, G                            curvature (Eq. 3), coupling (Eq. 4), G_dec (Eq. 6)
  n                                  number of replicates per condition
"""
import numpy as np
from itertools import combinations
from scipy.optimize import least_squares, minimize_scalar

# =============================================================================
# 1. PARAMETERS (manuscript Table 1, column "Correct model")
# =============================================================================
R = 8.314e-3                       # gas constant [kJ/(mol K)]

# The kinetics are specified by the rate constants at the reference
# temperature and by the activation energies.
T0 = 360.0                         # reference temperature [K]
K1_REF, K2_REF = 0.20, 0.80        # k1(T0), k2(T0) [1/min]
E1, E2 = 50.0, 70.0                # activation energies [kJ/mol]
# k = A exp(-E/RT)  =>  log A = log k(T0) + E / (R T0)   (15.096 and 23.164)
logA1 = np.log(K1_REF) + E1 / (R * T0)
logA2 = np.log(K2_REF) + E2 / (R * T0)
theta_true = np.array([logA1, E1, logA2, E2])

T_op = 360.0                       # fixed operating temperature [K] (86.9 C)
sigma = 0.005                      # measurement noise of a and b, one replicate [-]

# Experimental space Xi: where identification experiments may be run.
T_lo_exp, T_hi_exp = 320.0, 400.0  # [K]
tau_lo_exp, tau_hi_exp = 0.5, 20.0 # [min]
# Decision space U: admissible batch times of the process.
tau_lo_dec, tau_hi_dec = 0.5, 10.0 # [min]

N_GRID = 7                         # candidate grid: 7 temperatures x 7 batch times
N_POINTS = 4                       # conditions per design (= number of parameters)


# =============================================================================
# 2. REACTION MODEL
# =============================================================================
def rate_constants(T, theta):
    """Arrhenius rate constants k1, k2 [1/min] at temperature T [K].
    `theta` may be one parameter vector or an array of vectors (one per row)."""
    theta = np.asarray(theta, float)
    k1 = np.exp(theta[..., 0] - theta[..., 1] / (R * T))
    k2 = np.exp(theta[..., 2] - theta[..., 3] / (R * T))
    return k1, k2


def _b_from_k(k1, k2, tau):
    """Concentration of B for given rate constants, Eq. (26).  The case
    k2 = k1 is the mathematical limit of the formula (avoids 0/0); it does not
    occur inside the experimental range (the two constants are equal at 25 C)."""
    d = k2 - k1
    same = np.abs(d) < 1e-12
    d_safe = np.where(same, 1.0, d)
    b = np.where(same, k1 * tau * np.exp(-k1 * tau),
                 k1 / d_safe * (np.exp(-k1 * tau) - np.exp(-k2 * tau)))
    return b


def conc(tau, T, theta):
    """Dimensionless concentrations (a, b) of A and B after batch time tau at
    temperature T, Eq. (26): analytical solution of the isothermal batch
    reactor with a(0) = 1, b(0) = 0."""
    k1, k2 = rate_constants(T, theta)
    return np.exp(-k1 * tau), _b_from_k(k1, k2, tau)


# =============================================================================
# 3. DECISION PROBLEM AND REGRET
# =============================================================================
def J(tau, theta):
    """Objective of the decision: the yield of B at the operating temperature,
    J(tau; theta) = b(tau, T_op; theta)."""
    return conc(tau, T_op, theta)[1]


def tau_opt(theta):
    """Model-based optimal batch time u*(theta) (Eq. 1) in closed form, Eq. (27):

        tau* = ln(k2 / k1) / (k2 - k1),   rate constants at T_op,

    obtained from db/dtau = 0, and restricted to the admissible range U.
    Works for one parameter vector or for an array of vectors."""
    k1, k2 = rate_constants(T_op, theta)
    d = k2 - k1
    same = np.abs(d) < 1e-12
    tau = np.where(same, 1.0 / k1, np.log(k2 / k1) / np.where(same, 1.0, d))
    return np.clip(tau, tau_lo_dec, tau_hi_dec)


def true_optimum():
    """True optimal batch time and yield (tau* = 2.31 min, J* = 0.1575)."""
    t = float(tau_opt(theta_true))
    return t, float(J(t, theta_true))


def regret(tau):
    """Decision regret, Eq. (2): yield lost on the TRUE process by stopping the
    batch at tau instead of at the true optimum.  Never negative.

    Numerical note: the regrets of this case are of order 1e-7, the difference
    of two yields of order 0.16.  In double precision the yields carry about
    16 significant digits, so the difference is still accurate to about nine
    digits."""
    _, J_star = true_optimum()
    return J_star - J(tau, theta_true)


# =============================================================================
# 4. DECISION INFORMATION MATRIX G_dec (closed-form route)
# =============================================================================
def _dJ_dtau_parts(k1, k2, tau):
    """Pieces of the first derivative of the yield with respect to tau:
    dJ/dtau = k1/(k2-k1) * f,  f = k2 exp(-k2 tau) - k1 exp(-k1 tau)."""
    e1, e2 = np.exp(-k1 * tau), np.exp(-k2 * tau)
    return e1, e2, k2 * e2 - k1 * e1


def curvature_H(theta, tau):
    """Curvature of the objective at the decision, Eq. (3): H = -d2J/dtau2,
    by differentiating Eq. (26) twice.  Positive at a maximum; a small H means
    a flat optimum, which forgives a displaced batch time."""
    k1, k2 = rate_constants(T_op, theta)
    e1, e2, _ = _dJ_dtau_parts(k1, k2, tau)
    return float(-k1 / (k2 - k1) * (k1**2 * e1 - k2**2 * e2))


def coupling_B(theta, tau):
    """Decision-parameter coupling, Eq. (4): B_j = d/dtheta_j (dJ/dtau), a row
    vector with one entry per parameter.  It says how a parameter error tilts
    the optimality condition and thereby moves the optimal batch time.

    Obtained by the chain rule.  With g = dJ/dtau = k1/(k2-k1) * f:
        dg/dk1 =  k2/(k2-k1)^2 * f + k1/(k2-k1) * exp(-k1 tau) (k1 tau - 1)
        dg/dk2 = -k1/(k2-k1)^2 * f + k1/(k2-k1) * exp(-k2 tau) (1 - k2 tau)
    and, from k = exp(log A - E/RT):
        dk/d(log A) = k ,     dk/dE = -k / (R T_op).
    """
    k1, k2 = rate_constants(T_op, theta)
    d = k2 - k1
    e1, e2, f = _dJ_dtau_parts(k1, k2, tau)
    dg_dk1 = k2 / d**2 * f + k1 / d * e1 * (k1 * tau - 1.0)
    dg_dk2 = -k1 / d**2 * f + k1 / d * e2 * (1.0 - k2 * tau)
    RT = R * T_op
    return np.array([dg_dk1 * k1, -dg_dk1 * k1 / RT, dg_dk2 * k2, -dg_dk2 * k2 / RT])


def decision_information(theta):
    """Decision information matrix G_dec = B^T H^-1 B, Eq. (6), at theta.

    G_dec is the weight matrix of the decision-oriented criterion: it says how
    costly an error in each parameter direction is FOR THE DECISION.  Because
    the decision is a single number here, H is a scalar, B a row vector, and
    G_dec = B^T B / H has rank one: out of the four-dimensional parameter
    space, a single direction matters for the batch time.

    Returns a dict with tau* (Algorithm 1, step 2), H (step 3), B (step 4,
    closed-form variant) and G_dec (step 5)."""
    tau = float(tau_opt(theta))
    H = curvature_H(theta, tau)
    B = coupling_B(theta, tau)
    return dict(tau=tau, H=H, B=B, G=np.outer(B, B) / H)


# =============================================================================
# 5. THE SAME MATRIX BY THE RE-SOLVE ROUTE (Section 2.4)
# =============================================================================
def tau_opt_numerical(theta, xatol=1e-12):
    """Optimal batch time by a numerical optimizer instead of Eq. (27).  This
    is what has to be done when no closed form exists (the other two case
    studies)."""
    res = minimize_scalar(lambda t: -float(J(t, theta)), bounds=(tau_lo_dec, tau_hi_dec),
                          method='bounded', options={'xatol': xatol})
    return float(res.x)


def decision_information_resolve(theta, eps_u=1e-3, eps_theta=1e-3):
    """G_dec without any analytical derivative, Eq. (9):

        G_dec = (du*/dtheta)^T H (du*/dtheta)

    with  H         from central differences of J around the optimum (Eq. 10;
                    for a scalar decision the stencil reduces to the usual
                    second difference), and
          du*/dtheta from re-solving the decision problem at theta +/- eps
                    (Eq. 11): 2 x 4 = 8 optimizations.

    This is the practical route for models that are only available as a
    simulation, and it is provided here to show that both routes give the same
    matrix (see self_checks).

    A NOTE ON THE STEP SIZES.  The re-solved optimum is only as accurate as the
    optimizer.  At a maximum the objective is flat, so an optimizer that only
    compares function values cannot locate the optimum better than to roughly
    1e-8 relative (the square root of the machine precision).  Dividing this
    error by 2 eps_theta amplifies it, so eps_theta must be much larger than
    the optimizer error (Algorithm 1: "inner tolerance << eps"), and still
    small enough for the difference quotient to be accurate.  The value 1e-3
    satisfies both here."""
    tau = tau_opt_numerical(theta)
    H = -(float(J(tau + eps_u, theta)) - 2.0 * float(J(tau, theta))
          + float(J(tau - eps_u, theta))) / eps_u**2                      # Eq. (10)
    du = np.zeros(4)
    for j in range(4):
        tp = np.array(theta, float); tp[j] += eps_theta
        tm = np.array(theta, float); tm[j] -= eps_theta
        du[j] = (tau_opt_numerical(tp) - tau_opt_numerical(tm)) / (2 * eps_theta)   # Eq. (11)
    return dict(tau=tau, H=H, du_dtheta=du, G=np.outer(du, du) * H)       # Eq. (9)


# =============================================================================
# 6. SENSITIVITIES AND FISHER INFORMATION
# =============================================================================
def sensitivities(T, tau, theta):
    """Parameter sensitivities of the two measured concentrations at one
    experimental condition: (da/dtheta, db/dtheta), each with four entries.

    A measurement can only inform about a parameter if it is sensitive to it.
    The derivatives are analytical, by the chain rule through the rate
    constants (with e1 = exp(-k1 tau), e2 = exp(-k2 tau)):
        da/dk1 = -tau e1 ,                         da/dk2 = 0
        db/dk1 =  k2/(k2-k1)^2 (e1 - e2) - k1/(k2-k1) tau e1
        db/dk2 = -k1/(k2-k1)^2 (e1 - e2) + k1/(k2-k1) tau e2
        dk/d(log A) = k ,  dk/dE = -k / (R T).
    T and tau may be arrays of equal shape (the result gets a last axis of
    length four)."""
    T = np.asarray(T, float); tau = np.asarray(tau, float)
    k1, k2 = rate_constants(T, theta)
    d = k2 - k1
    e1, e2 = np.exp(-k1 * tau), np.exp(-k2 * tau)
    da_dk1 = -tau * e1
    db_dk1 = k2 / d**2 * (e1 - e2) - k1 / d * tau * e1
    db_dk2 = -k1 / d**2 * (e1 - e2) + k1 / d * tau * e2
    RT = R * T
    sa = np.stack([da_dk1 * k1, -da_dk1 * k1 / RT, np.zeros_like(d), np.zeros_like(d)], axis=-1)
    sb = np.stack([db_dk1 * k1, -db_dk1 * k1 / RT, db_dk2 * k2, -db_dk2 * k2 / RT], axis=-1)
    return sa, sb


def fisher_point(T, tau, theta):
    """Fisher information contributed by ONE replicate at one condition.

    For independent Gaussian measurement errors it is
        (s_a s_a^T + s_b s_b^T) / sigma^2 ,
    with s_a, s_b the sensitivities of the two measurements.  It measures how
    much this experiment can tell about the parameters."""
    sa, sb = sensitivities(T, tau, theta)
    return (np.outer(sa, sa) + np.outer(sb, sb)) / sigma**2


def fisher(design, theta):
    """Fisher information I(xi, theta) of a design, one replicate per
    condition.  Information is additive over conditions, and its inverse is
    the covariance of the estimates: cov(theta_hat) ~ I^-1 / n for n
    replicates."""
    return sum(fisher_point(T, tau, theta) for T, tau in design)


def is_nonsingular(I, cond_limit=1e13):
    """True if the information matrix can be inverted safely, i.e. the design
    identifies all four parameters."""
    sv = np.linalg.svd(I, compute_uv=False)
    return bool(sv[-1] > 1e-8 and sv[0] / sv[-1] < cond_limit)


# =============================================================================
# 7. DESIGN CRITERIA AND DESIGN SEARCH
# =============================================================================
def log_det(I):
    """D-optimal criterion (Section 2.3): log det I, to be MAXIMIZED.  It
    measures the volume of the confidence region of all parameters together
    and treats all parameter directions alike."""
    return float(np.linalg.slogdet(I)[1])


def phi_dec(I, G):
    """Decision criterion Phi_dec = tr(I^-1 G_dec), Eq. (8), to be MINIMIZED.
    The parameter covariance I^-1 is weighted by G_dec, so only uncertainty in
    directions that move the decision counts.  With the rank-one G_dec of this
    case it equals B I^-1 B^T / H, a c-optimality criterion."""
    return float(np.trace(np.linalg.solve(I, G)))


def candidate_grid():
    """The 7 x 7 = 49 candidate conditions (T [K], tau [min]) on a regular grid
    of the experimental space (spacing about 13.3 K x 3.25 min)."""
    Ts = np.linspace(T_lo_exp, T_hi_exp, N_GRID)
    taus = np.linspace(tau_lo_exp, tau_hi_exp, N_GRID)
    return [(float(T), float(t)) for T in Ts for t in taus]


def design_search(theta, G):
    """Exhaustive search for the D-optimal and the decision-optimal four-point
    designs at the nominal parameters `theta` (Algorithm 1, step 6).

    All C(49, 4) = 211 876 subsets of the candidate grid are evaluated.  A
    design is admissible if it has at least two distinct temperatures (needed
    to separate the pre-exponential factor from the activation energy) and a
    nonsingular Fisher information.  Because information is additive, the 49
    per-condition matrices are computed once and summed for each subset.

    Returns (xi_D, xi_dec, number of admissible designs)."""
    cands = candidate_grid()
    F = np.array([fisher_point(T, t, theta) for T, t in cands])       # (49, 4, 4)
    combos = np.array(list(combinations(range(len(cands)), N_POINTS)))  # (211876, 4)
    I_all = F[combos].sum(axis=1)                                     # information of every subset
    # admissibility (a): at least two distinct temperatures
    T_index = combos // N_GRID                                        # grid row = temperature
    two_temps = (T_index.max(axis=1) != T_index.min(axis=1))
    # admissibility (b): nonsingular and well conditioned
    sv = np.linalg.svd(I_all, compute_uv=False)
    ok = two_temps & (sv[:, -1] > 1e-8) & (sv[:, 0] / sv[:, -1] < 1e13)
    idx = np.where(ok)[0]
    I_ok = I_all[idx]
    sign, logdet = np.linalg.slogdet(I_ok)
    crit_D = np.where(sign > 0, -logdet, np.inf)                      # minimize -log det I
    crit_dec = np.einsum('nii->n', np.linalg.solve(I_ok, np.broadcast_to(G, I_ok.shape)))
    crit_dec = np.where(crit_dec > 0, crit_dec, np.inf)               # minimize tr(I^-1 G_dec)
    xi_D = [cands[i] for i in combos[idx[int(np.argmin(crit_D))]]]
    xi_dec = [cands[i] for i in combos[idx[int(np.argmin(crit_dec))]]]
    return xi_D, xi_dec, int(len(idx))


# =============================================================================
# 8. ONE SIMULATED DATA SET AND ITS FIT (Table 2)
# =============================================================================
def simulate_means(design, n, rng):
    """Simulate the experiments of a design on the true process: n replicate
    batches per condition, a and b measured with noise sigma.

    Only the replicate MEANS are needed for the fit, and the mean of n
    measurements has the noise sigma / sqrt(n); the means are drawn directly.
    Returns an array of shape (number of conditions, 2) with columns (a, b)."""
    T = np.array([p[0] for p in design]); tau = np.array([p[1] for p in design])
    a, b = conc(tau, T, theta_true)
    return np.column_stack([a, b]) + rng.normal(0.0, sigma / np.sqrt(n), (len(design), 2))


# Deterministic perturbations of the starting point (log A1, E1, log A2, E2),
# used to start the fit from several points.
FIT_PERTURB = [np.zeros(4),
               np.array([0.15, 1.0, 0.15, 1.0]), np.array([-0.15, -1.0, -0.15, -1.0]),
               np.array([0.15, -1.0, -0.15, 1.0]), np.array([-0.15, 1.0, 0.15, -1.0])]


def fit(design, data, n, theta0=None):
    """Fit the model to the replicate means (Algorithm 1, step 7).

    With independent Gaussian errors of known standard deviation, the maximum
    likelihood estimate is the weighted least-squares fit.  Care is taken that
    the result is a converged minimum:
      * the Jacobian is analytical (the sensitivities above), so no
        finite-difference step has to be chosen;
      * the termination tolerances are tight (1e-13);
      * the fit is started from five points; all must reach the same minimum,
        and the spread of their solutions is returned (`theta_spread`).

    Returns a dict: theta (estimate), cost (0.5 x sum of squared residuals in
    units of the noise of a replicate mean), status and optimality of the
    solver, converged, theta_spread, n_starts."""
    theta0 = theta_true if theta0 is None else np.asarray(theta0, float)
    T = np.array([p[0] for p in design]); tau = np.array([p[1] for p in design])
    s = sigma / np.sqrt(n)                         # noise of a replicate mean

    def resid(th):
        a, b = conc(tau, T, th)
        return np.concatenate([a - data[:, 0], b - data[:, 1]]) / s

    def jac(th):
        sa, sb = sensitivities(T, tau, th)
        return np.vstack([sa, sb]) / s

    sols = []
    for p in FIT_PERTURB:
        r = least_squares(resid, theta0 + p, jac=jac, method='lm', x_scale='jac',
                          xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=2000)
        sols.append(r)
    best = min(sols, key=lambda r: r.cost)
    spread = float(max(np.max(np.abs(r.x - best.x)) for r in sols))
    return dict(theta=best.x, cost=float(best.cost), status=int(best.status),
                optimality=float(best.optimality), converged=bool(best.status > 0),
                theta_spread=spread, n_starts=len(sols))


def conf_halfwidth(design, theta_hat, n, z=1.96):
    """95% confidence half-widths of the four parameters from the Fisher
    information evaluated at the estimate:  z * sqrt( diag(I^-1) / n )."""
    return z * np.sqrt(np.diag(np.linalg.inv(fisher(design, theta_hat))) / n)


# =============================================================================
# 9. EXPECTED REGRET AND ITS MONTE CARLO CHECK (Figure 2)
# =============================================================================
def expected_regret(I, G, n):
    """Leading-order expected regret, Eq. (7): E[R_n] = tr(I^-1 G_dec) / (2 n)."""
    return phi_dec(I, G) / (2.0 * n)


def mc_regret(I, n, nmc, rng, chunk=250_000):
    """Monte Carlo check of Eq. (7) at n replicates per condition.

    The estimate is drawn from its asymptotic distribution N(theta, I^-1 / n);
    for every draw the optimal batch time is recomputed (Eq. 27) and its regret
    evaluated exactly on the true process (Eq. 2).  This tests the quadratic
    expansion of the regret, i.e. the step from parameter error to regret; it
    does not test the finite-sample behavior of the estimator (Section 3.1).

    Returns (mean regret, its standard error, share of draws whose batch time
    hit a bound of the decision range)."""
    L = np.linalg.cholesky(np.linalg.inv(I) / n)   # for correlated normal draws
    tot = tot2 = 0.0; clipped = 0; done = 0
    while done < nmc:
        m = min(chunk, nmc - done)
        th = theta_true + rng.standard_normal((m, 4)) @ L.T    # possible estimates
        tau = tau_opt(th)                                      # their decisions, Eq. (27)
        r = regret(tau)                                        # their regrets, Eq. (2)
        tot += r.sum(); tot2 += (r**2).sum()
        clipped += int(np.sum((tau <= tau_lo_dec) | (tau >= tau_hi_dec)))
        done += m
    mean = tot / nmc
    var = max(tot2 / nmc - mean**2, 0.0) * nmc / (nmc - 1)
    return float(mean), float(np.sqrt(var / nmc)), clipped / nmc


# =============================================================================
# 10. SELF-CHECKS OF THE CLOSED FORMS
# =============================================================================
def self_checks(theta=None):
    """Compare every analytical expression with an independent numerical
    evaluation.  Returns the largest relative differences; all should be small
    (the numerical side limits the agreement to about 1e-6 .. 1e-4)."""
    theta = theta_true if theta is None else np.asarray(theta, float)
    di = decision_information(theta)
    tau, H, B = di['tau'], di['H'], di['B']
    rel = lambda x, y: float(np.max(np.abs(np.asarray(x) - np.asarray(y)) / np.abs(np.asarray(y))))
    out = {}
    # optimal batch time: Eq. (27) against a numerical optimizer
    out['tau_closed_vs_optimizer'] = rel(tau_opt_numerical(theta), tau)
    # curvature H: closed form against a second difference
    h = 1e-3
    H_fd = -(float(J(tau + h, theta)) - 2 * float(J(tau, theta)) + float(J(tau - h, theta))) / h**2
    out['H_closed_vs_fd'] = rel(H_fd, H)
    # coupling B: closed form against mixed central differences
    e = 1e-4
    B_fd = np.zeros(4)
    for j in range(4):
        tp = theta.copy(); tp[j] += e
        tm = theta.copy(); tm[j] -= e
        gp = (float(J(tau + e, tp)) - float(J(tau - e, tp))) / (2 * e)
        gm = (float(J(tau + e, tm)) - float(J(tau - e, tm))) / (2 * e)
        B_fd[j] = (gp - gm) / (2 * e)
    out['B_closed_vs_fd'] = rel(B_fd, B)
    # sensitivities: closed form against central differences, over the candidate grid
    worst = 0.0
    for T, t in candidate_grid():
        sa, sb = sensitivities(T, t, theta)
        for k, s in enumerate((sa, sb)):
            fd = np.zeros(4)
            for j in range(4):
                tp = theta.copy(); tp[j] += 1e-5
                tm = theta.copy(); tm[j] -= 1e-5
                fd[j] = (conc(t, T, tp)[k] - conc(t, T, tm)[k]) / 2e-5
            scale = max(np.max(np.abs(s)), 1e-12)
            worst = max(worst, float(np.max(np.abs(fd - s)) / scale))
    out['sensitivities_closed_vs_fd'] = worst
    # G_dec: closed-form route (Eq. 6) against the re-solve route (Eqs. 9-11)
    Gr = decision_information_resolve(theta)['G']
    out['Gdec_closed_vs_resolve'] = float(np.max(np.abs(Gr - di['G'])) / np.max(np.abs(di['G'])))
    return out
