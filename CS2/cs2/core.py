"""
CS2 core computations: consecutive reaction A -> B -> C with an unmodeled
kinetic transition (manuscript Section 3.3).

THE SITUATION IN ONE PARAGRAPH
------------------------------
The true rate constant of the second step, k2(T), changes its activation
energy at a transition temperature T_tr (Eq. 28).  The engineer does not know
this and fits a single Arrhenius law for k2 over the whole temperature range.
The fitted model is then used to choose the operating temperature T and the
batch time tau that maximize an economic objective (Eq. 29).  The question of
the case study: at which temperatures should the kinetic experiments be run so
that this DECISION is good, even though the model is structurally wrong?

HOW THIS FILE IS ORGANIZED (top to bottom)
------------------------------------------
  1. Parameters                      Table 1 of the manuscript
  2. True process                    Eqs. (26), (28), (29)
  3. Model used by the engineer      single Arrhenius law for k2
  4. Optimal decision and regret     Eqs. (1), (2)
  5. Sensitivities and information   Fisher information; score covariance, Eq. (13)
  6. Decision information matrix     G_dec, Eqs. (3), (4), (6)
  7. Pseudo-true parameter and bias  Eqs. (12), (14)
  8. Extended design criterion       Eqs. (15), (16)
  9. Design search                   D-optimal criterion, greedy selection
 10. Data simulation and fitting     maximum likelihood = least squares here
 11. Mismatch class (piecewise k2)   the class "Delta" of Section 2.6
 12. Diagnosis of the screening data Algorithm 2, step 2
 13. Data-reuse rule                 Algorithm 2, step 4

Everything here is pure computation: nothing runs at import and nothing is
printed.  The driver scripts run_oracle.py and run_sequential.py call these
functions and store the results.

NOTATION (code name -> manuscript symbol)
-----------------------------------------
  theta   = [log A1, E1, log A2, E2]   parameter vector of the model (Section 3.2)
  u       = [T, tau]                   decision: temperature [K], batch time [min]
  temps   = list of temperatures [K]   an experiment design xi (repeats allowed)
  I       = Fisher information matrix  I(xi, theta), per replicate
  Jm      = score covariance           Omega(xi, theta*) of Eq. (13)
  G       = decision information       G_dec of Eq. (6)
  truth_fn(T) -> (a, b)                the response assumed to be "the truth":
                                       the real process (oracle), or a fitted
                                       mismatch model (plug-in truth, Section 2.6)

All temperatures inside the code are in kelvin; the drivers convert to deg C
for the stored results.  Activation energies are in kJ/mol.
"""
import warnings
import numpy as np
from itertools import combinations
from scipy.optimize import minimize, least_squares
from scipy.stats import chi2 as chi2_dist

# Least-squares solvers probe extreme parameter values (exp overflow gives
# inf/nan residuals, which the solver rejects on its own).  The resulting numpy
# warnings are expected and harmless, so they are silenced.
warnings.filterwarnings('ignore', category=RuntimeWarning)


# =============================================================================
# 1. PARAMETERS (manuscript Table 1, column "Transition")
# =============================================================================
R = 8.314e-3                       # gas constant [kJ/(mol K)]

# Step 1 (A -> B): identical in the true process and in the model.
logA1, E1 = 15.096, 50.0           # log pre-exponential [-], activation energy [kJ/mol]

# Step 2 (B -> C) BELOW the transition.  This is also the nominal model.
logA2_lo, E2_lo = 23.164, 70.0

# Step 2 ABOVE the transition: higher activation energy, unknown to the engineer.
E2_hi = 130.0
T_trans = 353.0                    # transition temperature [K] (79.85 C; "80 C" in the text)
# The pre-exponential factor above the transition is not free: k2 must be
# continuous at T_trans (text below Eq. 28), which gives log A2,h = 43.61.
logA2_hi = logA2_lo + (E2_hi - E2_lo) / (R * T_trans)

# Economic objective, Eq. (29): J = b - c_T (T - T_ref) - c_tau tau.
T_ref_cost = 293.15                # reference temperature of the heating cost [K]
c_T, c_tau = 5e-4, 8e-3            # heating cost [1/K], batch-time cost [1/min]

sigma = 0.01                       # measurement noise of a and b, one replicate [-]

# Experimental range of the temperature, and admissible range of the decision.
T_lo_exp, T_hi_exp = 320.0, 400.0  # [K]
tau_lo_dec, tau_hi_dec = 0.5, 20.0 # [min]

# One "experimental condition" = one temperature at which replicate batches are
# run; a and b are sampled at these four times in every batch.
TAU_SAMPLES = np.array([0.5, 1.5, 3.5, 7.0])   # [min]

# The 14 candidate temperatures a design may use (equally spaced, repeats allowed).
T_cands = np.linspace(T_lo_exp, T_hi_exp, 14)

# Nominal parameter vector: the engineer's prior guess, at which the locally
# optimal designs are computed (Section 2.3, "locality problem").
theta_nom = np.array([logA1, E1, logA2_lo, E2_lo])

# Bounds of the piecewise mismatch class (Section 2.6):
# [log A1, E1, log A2, E2 below, E2 above, T_tr].  They also act as the support
# of the prior on the mismatch: a transition is searched only inside them.
PW_LB = np.array([10.0, 30.0, 15.0, 40.0, 40.0, T_lo_exp + 2.0])
PW_UB = np.array([20.0, 70.0, 30.0, 110.0, 220.0, T_hi_exp - 2.0])
TTR_GRID_STEP = 1.0                # grid step of the profile likelihood of T_tr [K]


# =============================================================================
# 2. TRUE PROCESS (what "nature" does; used to generate data and to score decisions)
# =============================================================================
def k1_true(T):
    """Rate constant of A -> B [1/min], Arrhenius law."""
    return np.exp(logA1) * np.exp(-E1 / (R * T))


def k2_true(T):
    """Rate constant of B -> C [1/min] with the kinetic transition, Eq. (28)."""
    if T <= T_trans:
        return np.exp(logA2_lo) * np.exp(-E2_lo / (R * T))
    return np.exp(logA2_hi) * np.exp(-E2_hi / (R * T))


def _ab(k1, k2, tau):
    """Dimensionless concentrations of A and B after batch time tau, Eq. (26).

    Analytical solution of the isothermal batch reactor with a(0) = 1,
    b(0) = 0.  The branch k2 == k1 is the mathematical limit of the general
    formula (it avoids a division by zero)."""
    tau = np.asarray(tau, float)
    a = np.exp(-k1 * tau)
    if abs(k2 - k1) < 1e-12:
        b = k1 * tau * np.exp(-k1 * tau)
    else:
        b = np.maximum(0.0, k1 / (k2 - k1) * (np.exp(-k1 * tau) - np.exp(-k2 * tau)))
    return a, b


def true_traj(T):
    """True (a, b) at the four sampling times of one condition at temperature T."""
    return _ab(k1_true(T), k2_true(T), TAU_SAMPLES)


def J_true(u):
    """Economic objective on the TRUE process, Eq. (29): yield of B minus the
    heating cost and the batch-time cost.  u = [T (K), tau (min)]."""
    T, tau = u
    _, b = _ab(k1_true(T), k2_true(T), tau)
    return float(b) - c_T * (T - T_ref_cost) - c_tau * tau


# =============================================================================
# 3. MODEL USED BY THE ENGINEER (single Arrhenius law for both steps)
# =============================================================================
def _k_model(theta, T):
    """Model rate constants.  k2 follows ONE Arrhenius law at all temperatures:
    this is the structural error of the case study."""
    k1 = np.exp(theta[0]) * np.exp(-theta[1] / (R * T))
    k2 = np.exp(theta[2]) * np.exp(-theta[3] / (R * T))
    return k1, k2


def model_traj(theta, T):
    """Model prediction of (a, b) at the four sampling times (the "y hat")."""
    k1, k2 = _k_model(theta, T)
    return _ab(k1, k2, TAU_SAMPLES)


def J_model(u, theta):
    """The same economic objective, Eq. (29), as PREDICTED by the model."""
    T, tau = u
    k1, k2 = _k_model(theta, T)
    _, b = _ab(k1, k2, tau)
    return float(b) - c_T * (T - T_ref_cost) - c_tau * tau


# =============================================================================
# 4. OPTIMAL DECISION AND REGRET
# =============================================================================
def argmax_generic(Jfun, n_starts=10):
    """Maximize an objective J(u) over the decision box: this solves Eq. (1).

    A coarse grid (n_starts x n_starts) finds the right basin, a gradient-based
    refinement (L-BFGS-B) polishes it.  The optimum is found to about 1e-9 in
    J, far below the smallest regrets reported.  Returns (u_opt, J_opt)."""
    best_v, best_u = -np.inf, None
    for Tc in np.linspace(47, 127, n_starts):            # grid in deg C
        for tau in np.linspace(0.5, 20, n_starts):
            v = Jfun([Tc + 273.15, tau])
            if v > best_v:
                best_v, best_u = v, [Tc + 273.15, tau]
    res = minimize(lambda u: -Jfun(u), best_u,
                   bounds=[(T_lo_exp, T_hi_exp), (tau_lo_dec, tau_hi_dec)],
                   method="L-BFGS-B")
    return res.x, -res.fun


def find_model_opt(theta, n_starts=10):
    """Model-based optimal decision u*(theta), Eq. (1): the operating point the
    engineer would choose if the model with parameters theta were right."""
    return argmax_generic(lambda u: J_model(u, theta), n_starts)


_TRUE_OPT = None


def true_optimum():
    """True optimal decision and its objective value, (u*, J*).  Computed once
    and cached.  (T* = 65.4 C, tau* = 6.31 min, J* = 0.1293, Table 1.)"""
    global _TRUE_OPT
    if _TRUE_OPT is None:
        u, J = argmax_generic(J_true, n_starts=25)
        _TRUE_OPT = (np.array(u), float(J))
    return _TRUE_OPT


def regret_true(u):
    """Decision regret, Eq. (2): the true performance lost by operating at u
    instead of at the true optimum.  Always evaluated on the TRUE process
    (Section 3.1).  It cannot be negative; the clipping at zero only removes
    optimizer round-off of order 1e-9."""
    return max(0.0, true_optimum()[1] - J_true(u))


def process_outcomes(u):
    """What a decision u actually delivers on the true process: yield,
    conversion, selectivity, the two cost terms, J and the regret (the
    "Process outcomes" block of Table 3)."""
    T, tau = u
    a, b = _ab(k1_true(T), k2_true(T), tau)
    a, b = float(a), float(b)
    XA = 1.0 - a
    return dict(T_C=T - 273.15, tau=tau, b=b, XA=XA, SB=b / max(XA, 1e-10),
                cost_T=c_T * (T - T_ref_cost), cost_tau=c_tau * tau, J=J_true(u),
                regret=true_optimum()[1] - J_true(u))


# =============================================================================
# 5. SENSITIVITIES AND INFORMATION
# =============================================================================
def sens(T, theta, eps=1e-5):
    """Parameter sensitivities of the model response at temperature T.

    Returns (sa, sb): the derivatives of a and b with respect to the four
    parameters at the four sampling times, each of shape (4 samples, 4
    parameters), by central finite differences.  These are the gradients
    "grad_theta y hat" that appear in the Fisher information and in Eq. (13)."""
    sa = np.zeros((len(TAU_SAMPLES), 4)); sb = np.zeros_like(sa)
    for j in range(4):
        tp = theta.copy(); tp[j] += eps
        tm = theta.copy(); tm[j] -= eps
        ap, bp = model_traj(tp, T); am, bm = model_traj(tm, T)
        sa[:, j] = (ap - am) / (2 * eps); sb[:, j] = (bp - bm) / (2 * eps)
    return sa, sb


def fisher_T(T, theta):
    """Fisher information contributed by ONE replicate batch at temperature T.

    For independent Gaussian measurement errors, the Fisher information is
    (sensitivities)^T (sensitivities) / sigma^2.  It measures how much the data
    of this condition can tell about the parameters; its inverse is the best
    achievable covariance of the estimates.  Information is additive over
    conditions, so a design's information is the sum over its temperatures."""
    sa, sb = sens(T, theta)
    return (sa.T @ sa + sb.T @ sb) / sigma**2


def sandwich_general(temps, theta_anchor, truth_fn):
    """The two matrices of the "sandwich" covariance for a design `temps`.

    When the model is structurally wrong, the covariance of the fitted
    parameters is no longer I^-1 / n but the sandwich I^-1 Omega I^-1 / n
    (Section 2.5).  This function returns both ingredients, summed over the
    design points and the sampled quantities:

        I     = sum_i g_i g_i^T / sigma^2                      (Fisher information)
        Omega = sum_i g_i g_i^T (delta_i^2 + sigma^2) / sigma^4      (Eq. 13)

    where g_i is the sensitivity of observation i and delta_i = truth - model
    is the mismatch at that observation.  If the model is right, delta = 0 and
    Omega = I, so the classical covariance is recovered.  Observations with a
    large mismatch inflate Omega: data taken where the model is wrong make the
    estimates scatter more.

    Returns (I, Jm), where Jm is Omega."""
    I = np.zeros((4, 4)); Jm = np.zeros((4, 4))
    for T in temps:
        sa, sb = sens(T, theta_anchor)
        at, bt = truth_fn(T)                       # assumed truth at this temperature
        am, bm = model_traj(theta_anchor, T)       # model prediction
        for s, d in ((sa, at - am), (sb, bt - bm)):          # d = mismatch delta
            for k in range(len(TAU_SAMPLES)):
                o = np.outer(s[k], s[k])                     # g g^T of one observation
                I += o / sigma**2
                Jm += o * (d[k]**2 + sigma**2) / sigma**4    # Eq. (13)
    return I, Jm


def is_nonsingular(I, cond_limit=1e13):
    """True if the information matrix can be inverted safely, i.e. the design
    identifies all four parameters (at least two distinct temperatures)."""
    sv = np.linalg.svd(I, compute_uv=False)
    return sv[-1] > 1e-8 and sv[0] / sv[-1] < cond_limit


# =============================================================================
# 6. DECISION INFORMATION MATRIX G_dec
# =============================================================================
def compute_Gdec(theta):
    """Decision information matrix G_dec = B^T H^-1 B, Eq. (6), at theta.

    G_dec is the weight matrix of the decision-oriented criterion.  It says how
    costly an error in each parameter direction is FOR THE DECISION:

      H (2x2)  curvature of the objective at the optimum, Eq. (3).  A flat
               optimum (small H) forgives a displaced decision.
      B (2x4)  decision-parameter coupling, Eq. (4): how a parameter error
               tilts the optimality condition and thereby moves the optimum.

    Both are obtained by central finite differences of the model objective
    (the closed-form route of Section 2.4; H as in Eq. 10).  Returns
    (G_dec, u*).  If H is not positive definite (no strict interior optimum),
    the expansion does not apply and (None, u*) is returned."""
    u0, _ = find_model_opt(theta)                  # model-based optimum u*(theta), Eq. (1)
    eps = 1e-4
    # --- H = - d2J/du2 at the optimum, Eq. (3), four-point stencil of Eq. (10)
    H = np.zeros((2, 2))
    for i in range(2):
        for j in range(2):
            up = u0.copy(); up[i] += eps; up[j] += eps
            um = u0.copy(); um[i] += eps; um[j] -= eps
            vp = u0.copy(); vp[i] -= eps; vp[j] += eps
            vm = u0.copy(); vm[i] -= eps; vm[j] -= eps
            H[i, j] = -(J_model(up, theta) - J_model(um, theta)
                        - J_model(vp, theta) + J_model(vm, theta)) / (4 * eps**2)
    if not np.all(np.linalg.eigvalsh(H) > 0):
        return None, u0
    # --- B = d2J/(du dtheta), Eq. (4): the gradient of J with respect to u,
    #     differentiated with respect to each parameter
    B = np.zeros((2, 4))
    for j in range(4):
        tp = theta.copy(); tp[j] += 1e-4
        tm = theta.copy(); tm[j] -= 1e-4
        for i in range(2):
            up = u0.copy(); up[i] += eps
            um = u0.copy(); um[i] -= eps
            gp = (J_model(up, tp) - J_model(um, tp)) / (2 * eps)   # dJ/du_i at theta + step
            gm = (J_model(up, tm) - J_model(um, tm)) / (2 * eps)   # dJ/du_i at theta - step
            B[i, j] = (gp - gm) / 2e-4
    return B.T @ np.linalg.inv(H) @ B, u0          # Eq. (6)


# =============================================================================
# 7. PSEUDO-TRUE PARAMETER AND BIAS FLOOR
# =============================================================================
def pseudo_true(temps, truth_fn, x0=None, rng=None, n_random=0):
    """Pseudo-true parameter theta*(xi), Eq. (12).

    A wrong model has no "true" parameters.  With more and more data, the fit
    converges instead to the parameter vector that reproduces the true response
    best AT THE DESIGN POINTS.  It is obtained here by fitting the model to the
    noise-free response `truth_fn` at the temperatures `temps`.  The important
    point: theta* depends on the design, because different temperatures expose
    the model to different amounts of mismatch.

    Several starting points are used (x0, two shifted values of the step-2
    parameters, optional random starts) and the best fit is returned, to avoid
    a local minimum of the least-squares problem."""
    x0 = theta_nom.copy() if x0 is None else np.asarray(x0, float)

    def resid(theta):
        r = []
        for T in temps:
            at, bt = truth_fn(T)
            am, bm = model_traj(theta, T)
            r.append(at - am); r.append(bt - bm)
        return np.concatenate(r)
    starts = [x0, x0 + np.array([0, 0, 6.0, 20.0]), x0 + np.array([0, 0, -3.0, -10.0])]
    if n_random and rng is not None:
        starts += [x0 + rng.normal(0, [0.1, 1.0, 0.2, 4.0]) for _ in range(n_random)]
    best, best_cost = x0, np.inf
    for s in starts:
        try:
            res = least_squares(resid, s, method="lm", max_nfev=4000)
        except Exception:
            continue
        if res.cost < best_cost:
            best, best_cost = res.x, res.cost
    return best


def R_inf_of(temps, truth_fn, Jtruth, J_truth_star, x0=None):
    """Bias floor R_inf(xi), Eq. (14): the regret that remains with infinite data.

    The model fitted to an infinitely replicated design `temps` has parameters
    theta*; it recommends u*(theta*); the loss of that recommendation on the
    (assumed) truth is R_inf.  No amount of replication removes it, because it
    comes from the model structure, not from noise.

    Jtruth is the objective under the assumed truth and J_truth_star its
    maximum.  Returns (R_inf, theta*, u*(theta*))."""
    th = pseudo_true(temps, truth_fn, x0)
    u, _ = find_model_opt(th, n_starts=8)
    return max(0.0, J_truth_star - Jtruth(u)), th, u


# =============================================================================
# 8. EXTENDED (MISSPECIFICATION-AWARE) DESIGN CRITERION
# =============================================================================
def extended_criterion(temps, theta_anchor, G_anchor, truth_fn, Jtruth,
                       J_truth_star, n_rep):
    """Expected regret of a design under structural model error, Eq. (15).
    Minimizing it over the design is the decision-oriented criterion, Eq. (16).

        criterion = R_inf(xi) + tr( I^-1 Omega I^-1 G_dec ) / (2 n)
                    |_______|   |_______________________________|
                    bias term          variance term

      bias term      regret left with infinite data, Eq. (14)
      variance term  regret caused by the scatter of the estimates; the
                     sandwich covariance I^-1 Omega I^-1 weighted by G_dec

    The variance term is evaluated at the anchor parameters (theta_anchor,
    G_anchor), the one-step approximation described below Eq. (16); the bias
    term needs a least-squares projection for every candidate design.

    `truth_fn` and `Jtruth` define what is taken as the truth:
      * the real process       -> oracle designs (run_oracle.py, arm d)
      * a fitted mismatch model-> plug-in truth of the sequential scheme
                                  (Algorithm 2, step 3; arm c)

    n_rep is the number of replicate batches per condition.
    Returns (criterion, bias term, variance term); (inf, nan, nan) if the
    design does not identify the parameters."""
    R_inf_hat, _, _ = R_inf_of(temps, truth_fn, Jtruth, J_truth_star, theta_anchor)
    I, Jm = sandwich_general(temps, theta_anchor, truth_fn)
    if not is_nonsingular(I):
        return np.inf, np.nan, np.nan
    Ii = np.linalg.inv(I)
    var = np.trace(Ii @ Jm @ Ii @ G_anchor) / (2.0 * n_rep)
    return R_inf_hat + var, R_inf_hat, var


# =============================================================================
# 9. DESIGN SEARCH
# =============================================================================
def dopt_crit_factory(theta_anchor):
    """Classical D-optimal criterion at theta_anchor (Section 2.3).

    Returns a function crit(temps) = -log det I(xi, theta).  The search
    routines MINIMIZE their criterion, so the sign is flipped: minimizing
    -log det I is maximizing the determinant of the Fisher information.  The
    per-temperature information matrices are cached, since information is
    additive."""
    cache = {}

    def crit(temps):
        I = np.zeros((4, 4))
        for T in temps:
            if T not in cache:
                cache[T] = fisher_T(T, theta_anchor)
            I = I + cache[T]
        if not is_nonsingular(I):
            return np.inf
        s, ld = np.linalg.slogdet(I)
        return -ld if s > 0 else np.inf
    return crit


def greedy_design(seed_temps, n_add, crit_fn):
    """Greedy forward selection (Section 3.1): starting from `seed_temps`, add
    n_add temperatures one at a time, each time the candidate that gives the
    lowest criterion.  A temperature may be picked more than once (replication
    at a condition).  All arms use this same search, so that they differ only
    in the criterion."""
    design = list(seed_temps)
    for _ in range(n_add):
        best_c, best_T = np.inf, None
        for T in T_cands:
            c = crit_fn(design + [T])
            if c < best_c:
                best_c, best_T = c, T
        if best_T is None:
            best_T = T_cands[len(design) % len(T_cands)]
        design.append(best_T)
    return design


def best_seed_pair(crit_fn):
    """Best pair of distinct temperatures for a criterion (exhaustive).  Two
    distinct temperatures are the minimum that identifies the Arrhenius
    parameters, so every greedy search starts from such a pair."""
    best_c, best_pair = np.inf, None
    for i, j in combinations(range(len(T_cands)), 2):
        c = crit_fn([T_cands[i], T_cands[j]])
        if c < best_c:
            best_c, best_pair = c, [T_cands[i], T_cands[j]]
    return best_pair


# =============================================================================
# 10. DATA SIMULATION AND FITTING
# =============================================================================
def simulate_data(temps, rng, n_rep):
    """Simulate the experiments of a design on the TRUE process.

    For every temperature, n_rep replicate batches are run and a, b are
    measured at the four sampling times with noise sigma.  Only the replicate
    MEANS are needed for the fit, and the mean of n_rep measurements has the
    noise sigma / sqrt(n_rep); the means are therefore drawn directly."""
    out = []
    for T in temps:
        at, bt = true_traj(T)
        out.append({"T": float(T),
                    "a": at + rng.normal(0.0, sigma / np.sqrt(n_rep), len(TAU_SAMPLES)),
                    "b": bt + rng.normal(0.0, sigma / np.sqrt(n_rep), len(TAU_SAMPLES))})
    return out


def _resid_smooth(theta, data):
    """Residuals (measured minus model) of the single-Arrhenius model."""
    r = []
    for d in data:
        am, bm = model_traj(theta, d["T"])
        r.append(d["a"] - am); r.append(d["b"] - bm)
    return np.concatenate(r)


def fit_smooth(data, x0_list=None):
    """Fit the engineer's (single-Arrhenius) model to data.

    With Gaussian noise of equal variance, the maximum likelihood estimate is
    the least-squares fit (Section 3.1).  Three starting points guard against
    local minima.  Returns (theta_hat, SSR), where SSR is the sum of squared
    residuals of the replicate means."""
    if x0_list is None:
        x0_list = [theta_nom, theta_nom + np.array([0, 0, 6.0, 20.0]),
                   theta_nom + np.array([0, 0, -3.0, -10.0])]
    best, best_cost = None, np.inf
    for x0 in x0_list:
        try:
            res = least_squares(_resid_smooth, x0, args=(data,), method="lm", max_nfev=4000)
        except Exception:
            continue
        if res.cost < best_cost:
            best, best_cost = res.x, res.cost
    return best, 2.0 * best_cost       # least_squares returns cost = SSR / 2


# =============================================================================
# 11. MISMATCH CLASS: PIECEWISE ARRHENIUS LAW FOR k2 (the class Delta, Section 2.6)
# =============================================================================
# The engineer does not know the truth, but can name a plausible failure mode:
# "the activation energy of step 2 may change at some unknown temperature".
# This family of candidate truths has six parameters,
#     th = [log A1, E1, log A2 (below), E2 (below), E2 (above), T_tr],
# and contains the single-Arrhenius model as the special case E2 above = below.
def k2_pw(T, th):
    """k2 of the mismatch class: Arrhenius below T_tr = th[5], a second
    activation energy th[4] above it, continuous at T_tr (same form as Eq. 28)."""
    if T <= th[5]:
        return np.exp(th[2]) * np.exp(-th[3] / (R * T))
    logA2h = th[2] + (th[4] - th[3]) / (R * th[5])
    return np.exp(logA2h) * np.exp(-th[4] / (R * T))


def pw_traj(th, T):
    """(a, b) at the sampling times predicted by a member of the mismatch class."""
    k1 = np.exp(th[0]) * np.exp(-th[1] / (R * T))
    return _ab(k1, k2_pw(T, th), TAU_SAMPLES)


def J_pw(u, th):
    """Economic objective, Eq. (29), under a member of the mismatch class."""
    T, tau = u
    k1 = np.exp(th[0]) * np.exp(-th[1] / (R * T))
    _, b = _ab(k1, k2_pw(T, th), tau)
    return float(b) - c_T * (T - T_ref_cost) - c_tau * tau


def _resid_pw(th, data):
    """Residuals (measured minus predicted) of a member of the mismatch class."""
    r = []
    for d in data:
        am, bm = pw_traj(th, d["T"])
        r.append(d["a"] - am); r.append(d["b"] - bm)
    return np.concatenate(r)


def fit_pw_fixed_ttr(data, Ttr, x0=None):
    """Fit the mismatch class with the transition temperature held FIXED at Ttr.

    The remaining five parameters are fitted by bounded least squares from
    several starting values of the upper activation energy.  This is the
    building block of the profile likelihood below.
    Returns (th with 6 entries, SSR)."""
    lb, ub = PW_LB[:5], PW_UB[:5]
    starts = [np.array([logA1, E1, logA2_lo, E2_lo, e]) for e in (100.0, 130.0, 180.0)]
    if x0 is not None:
        starts.insert(0, np.clip(np.asarray(x0, float)[:5], lb + 1e-9, ub - 1e-9))
    best, best_cost = None, np.inf
    for s in starts:
        try:
            res = least_squares(lambda p: _resid_pw(np.r_[p, Ttr], data), s,
                                bounds=(lb, ub), method="trf", max_nfev=4000,
                                xtol=1e-12, ftol=1e-12)
        except Exception:
            continue
        if res.cost < best_cost:
            best, best_cost = res.x, res.cost
    return np.r_[best, Ttr], 2.0 * best_cost


# =============================================================================
# 12. DIAGNOSIS OF THE SCREENING DATA (Algorithm 2, step 2)
# =============================================================================
def profile_ttr(data, n_rep, level=0.95, step=TTR_GRID_STEP):
    """Profile likelihood of the transition temperature T_tr and its interval.

    WHAT A PROFILE LIKELIHOOD IS.  To see how well the data determine ONE
    parameter (here T_tr), fix it at a trial value, re-fit all the other
    parameters, and record how good the best fit is.  Repeating this over a
    grid of trial values gives the profile.  Trial values at which the fit is
    almost as good as the overall best fit cannot be ruled out by the data;
    they form the confidence interval (reference [37] of the manuscript).

    HOW "ALMOST AS GOOD" IS MEASURED.  For Gaussian noise, the likelihood-ratio
    statistic of a trial value is  n_rep * (SSR(T_tr) - SSR_min) / sigma^2,
    and the trial value is inside the interval if this statistic is below the
    chi-square quantile with one degree of freedom (3.84 at the 95% level).

    WHY THIS MATTERS HERE.  With a single screening temperature above the
    transition, the data cannot tell WHERE the transition is from HOW LARGE it
    is: the profile is flat over a wide range (75 to 109 C on average,
    Section 3.3), and a single "best" value inside it would be arbitrary.

    The interval edges are refined by bisection between grid points.  The
    interval is conditional on the bounds of the mismatch class (PW_LB, PW_UB).

    Returns a dict: grid and SSR profile, the minimizer T_min with its fitted
    parameters, the interval [lo, hi] in K, and whether the interval is one
    contiguous block."""
    grid = np.arange(PW_LB[5], PW_UB[5] + 1e-9, step)
    fits = [fit_pw_fixed_ttr(data, T) for T in grid]
    ssr = np.array([f[1] for f in fits])
    i = int(np.argmin(ssr))
    ssr_min = ssr[i]
    thr = chi2_dist.ppf(level, 1)                       # 3.84 for level = 0.95
    inside = n_rep * (ssr - ssr_min) / sigma**2 <= thr  # grid points inside the interval

    def lr(T):
        # likelihood-ratio statistic of a trial transition temperature
        return n_rep * (fit_pw_fixed_ttr(data, T)[1] - ssr_min) / sigma**2

    def edge(a, b):                 # bisection: a is inside the interval, b outside
        for _ in range(8):
            m = 0.5 * (a + b)
            if lr(m) <= thr:
                a = m
            else:
                b = m
        return a
    idx = np.where(inside)[0]
    j0, j1 = idx.min(), idx.max()     # first and last grid point inside
    lo = edge(grid[j0], grid[j0 - 1]) if j0 > 0 else grid[0]
    hi = edge(grid[j1], grid[j1 + 1]) if j1 < len(grid) - 1 else grid[-1]
    contiguous = bool(np.all(inside[j0:j1 + 1]))
    return dict(grid=grid, ssr=ssr, T_min=float(grid[i]), theta_min=fits[i][0],
                ssr_min=float(ssr_min), interval=[float(lo), float(hi)],
                contiguous=contiguous)


def diagnose(data_screen, n_rep, ttr_rule='lower', level=0.95, alpha=0.05):
    """Diagnosis of the screening data: Algorithm 2, step 2.

    Three things are done with the D-optimal screening data:

    1. LACK-OF-FIT TEST.  Is the single-Arrhenius model good enough?  The
       model and the richer mismatch class are both fitted, and the improvement
       of the fit is compared with what noise alone would produce:
           stat = n_rep * (SSR_model - SSR_class) / sigma^2 ,
       referred to the chi-square distribution with 2 degrees of freedom (the
       class has two extra parameters; 95% threshold = 6.0).  A larger value
       means the model is rejected and a mismatch is "detected".  The reference
       distribution is only approximate, because T_tr has no meaning if there
       is no transition (reference [39]); this is immaterial here, since the
       statistic is at least 262 in every repetition.

    2. WHERE IS THE MISMATCH?  The profile-likelihood interval of T_tr
       (see profile_ttr).

    3. PLUG-IN TRUTH.  A member of the mismatch class is chosen to stand in
       for the unknown truth in the extended criterion (Section 2.6).  The
       transition temperature of this plug-in is set by `ttr_rule`:
         'lower'  the LOWER end of the interval (default; the conservative
                  rule of Algorithm 2: it attributes more of the temperature
                  range to the mismatch and never trusts an untested
                  temperature);
         'point'  the profile minimizer (arbitrary inside a flat profile;
                  provided to show why the conservative rule is needed).

    Returns a dict with the model fit (theta_hat), the test statistic and its
    verdict, the interval, the plug-in parameters, and two functions that
    evaluate the plug-in truth: truth_fn(T) -> (a, b) and Jtruth(u).  If no
    mismatch is detected, the fitted model itself is the plug-in truth and the
    scheme reduces to the correctly specified case."""
    th_s, ssr_s = fit_smooth(data_screen)                    # the engineer's model
    prof = profile_ttr(data_screen, n_rep, level)            # the mismatch class
    stat = n_rep * max(ssr_s - prof['ssr_min'], 0.0) / sigma**2
    detected = bool(stat > chi2_dist.ppf(1 - alpha, 2))
    if ttr_rule == 'lower':
        T_plug = prof['interval'][0]
        th_pw, _ = fit_pw_fixed_ttr(data_screen, T_plug, x0=prof['theta_min'])
    elif ttr_rule == 'point':
        T_plug, th_pw = prof['T_min'], prof['theta_min']
    else:
        raise ValueError(ttr_rule)
    if detected:
        truth_fn = lambda T: pw_traj(th_pw, T)
        Jtruth = lambda u: J_pw(u, th_pw)
    else:
        truth_fn = lambda T: model_traj(th_s, T)
        Jtruth = lambda u: J_model(u, th_s)
    return {"theta_hat": th_s, "ssr_smooth": ssr_s, "theta_pw": th_pw,
            "detected": detected, "stat": stat, "T_plug": T_plug if detected else None,
            "T_min": prof['T_min'], "interval": prof['interval'],
            "contiguous": prof['contiguous'], "profile_ssr": prof['ssr'],
            "profile_grid": prof['grid'], "truth_fn": truth_fn, "Jtruth": Jtruth}


# =============================================================================
# 13. DATA-REUSE RULE (Algorithm 2, step 4)
# =============================================================================
def flag_high_mismatch(temps, diag):
    """Screening temperatures that must NOT be reused in the final fit.

    Screening conditions above the plug-in transition lie where the model is
    (assumed to be) wrong.  If they were refitted at face value, they would
    pull the parameters toward the mismatch again and bring back the bias that
    the second-stage design avoided (Section 2.6).  They are therefore flagged
    and excluded.  With the conservative rule, a condition that is in fact
    below the transition can be flagged as well; this wastes its data but
    introduces no bias."""
    if not diag["detected"]:
        return []
    return [T for T in temps if T > diag["T_plug"]]
