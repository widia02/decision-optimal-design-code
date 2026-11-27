"""
CS3 expected regret at the constraint-active optimum (manuscript Section 2.7;
validation in Section 3.4, "Validation of the constrained rate").

THE RESULT THAT IS CHECKED HERE
-------------------------------
At an interior optimum the regret is quadratic in the estimation error and
decays as 1/n.  At an optimum ON a constraint this changes.  The loss has a
kink at the true optimum: recommending a slightly too slow cooling wastes
minutes, a slightly too fast one violates the specification, and both cost in
proportion to the error (Eq. 23).  The regret is therefore FIRST order in the
estimation error and decays only as 1/sqrt(n):

    E[R_n]  ~  K / sqrt(n),     K = lambda / sqrt(2 pi) * sqrt( c^T Sigma c )     Eq. (24)

    c      = gradient of the constraint M_frac with respect to the parameters
             at the optimum, the vector c_dec of Eq. (22): the one parameter
             combination that moves the predicted constraint boundary
    Sigma  = covariance of the parameter estimates for one replicate:
             I^-1 for a correct model, the sandwich I^-1 Omega I^-1 under
             structural error (Section 2.5)
    lambda = penalty weight of the loss (cs3.decision.LAMBDA_M)

Under structural error, the bias floor R_inf (Eq. 14) is added, which gives the
upper bound of Eq. (25):  E[R_n] <~ R_inf + K / sqrt(n).

TWO INDEPENDENT EVALUATIONS OF THE CONSTANT K
---------------------------------------------
  K_formula   the closed-form expression of Eq. (24), with c by finite
              differences;
  K_direct    a Monte Carlo average of the local regret over random parameter
              errors, which uses neither c nor the slopes of the loss.
Their agreement checks the derivation; the Monte Carlo regret at several n
checks the 1/sqrt(n) rate (Figure 12) and the bound (Figure 13).

All Monte Carlo evaluations in this file draw the parameter estimate from its
asymptotic normal distribution.  They test the regret expansion, not the
finite-sample behavior of the estimator (Section 3.1); the latter is what the
four arms in cs3.arms do.  Each n has its own random stream.
"""
import numpy as np

from .decision import (tc_star, regret, penalized_loss, optimal_multiplier,
                       mfrac_at, LAMBDA_M, MFRAC_MAX)
from .measure import fisher, pseudo_true_full, measurement, weights


def _rng(seed, n):
    """Independent, reproducible random stream for each (seed, n)."""
    return np.random.default_rng([int(seed), int(n)])


def check_exactness(theta_star, lam=LAMBDA_M):
    """Check that the penalty weight exceeds the KKT multiplier (lambda > mu*),
    the condition under which the penalized and the constrained problems have
    the same minimizer (text below Eq. 20)."""
    mu = optimal_multiplier('model', theta_star)
    return {'mu_star': float(mu), 'lambda': lam, 'exact': bool(lam > mu)}


def sandwich(design, theta_star):
    """Sandwich covariance Sigma = I^-1 Omega I^-1 of the estimates (for one
    replicate) under structural model error, Section 2.5.

    I is the Fisher information of the design and Omega the score covariance
    of Eq. (13).  Written with residuals and sensitivities divided by the
    noise standard deviation ("whitened"):

        Omega = sum_j (r_j^2 + 1) g_j g_j^T ,

    where r_j = (truth - model) / sigma_j is the whitened mismatch of
    observation j at the pseudo-true parameters and g_j its whitened
    sensitivity.  The "+ 1" is the pure-noise part; without mismatch (r = 0)
    Omega = I and Sigma = I^-1, the classical covariance.  Observations with a
    large mismatch inflate the covariance."""
    I = fisher(design, theta_star)
    if I is None:
        return None
    y_true = measurement(design, 'true')
    y_mod = measurement(design, 'model', theta_star)
    w = weights(design)
    r = (y_true - y_mod) / w                       # whitened mismatch delta / sigma
    eps = 1e-4
    Jac = np.zeros((len(y_mod), len(theta_star)))  # whitened sensitivities g
    for k in range(len(theta_star)):
        tp = theta_star.copy(); tp[k] += eps
        tm = theta_star.copy(); tm[k] -= eps
        Jac[:, k] = (measurement(design, 'model', tp)
                     - measurement(design, 'model', tm)) / (2 * eps) / w
    Om = (Jac * (r**2 + 1.0)[:, None]).T @ Jac     # Omega, Eq. (13)
    Iinv = np.linalg.inv(I)
    return Iinv @ Om @ Iinv


def R_inf_full(design, tc_true=None):
    """Bias floor R_inf(xi) of a design, Eq. (14), in minutes.

    The model fitted to an infinitely replicated design has the pseudo-true
    parameters theta* (Eq. 12).  It places the constraint boundary at
    t_cool*(theta*), and the penalized loss of that cooling time on the true
    process, minus that of the true optimum, is R_inf.  This is the regret
    that no amount of replication removes.  It is the quantity mapped in the
    lower part of Figure 10 and the floor of Figure 13."""
    fr = pseudo_true_full(design)
    th = fr['x']
    tc = tc_star('model', th)
    return {'R_inf': float(regret(tc, tc_true=tc_true)), 'theta_star': th,
            'tc_star': float(tc), 'fit': {k: fr[k] for k in
                                          ('cost', 'status', 'nfev', 'converged')}}


def constraint_gradient(theta, tc0=None, eps=1e-3):
    """c_dec of Eq. (22): the gradient of the constraint M_frac(t_cool*; theta)
    with respect to the parameters, at the model-based optimum, by central
    differences.  It tells which parameter errors move the predicted constraint
    boundary, and how strongly."""
    if tc0 is None:
        tc0 = tc_star('model', theta)
    c = np.zeros(len(theta))
    for k in range(len(theta)):
        tp = theta.copy(); tp[k] += eps
        tm = theta.copy(); tm[k] -= eps
        c[k] = (mfrac_at(tc0, 'model', tp) - mfrac_at(tc0, 'model', tm)) / (2 * eps)
    return c


def K_formula(theta, Sigma, lam=LAMBDA_M):
    """Leading constant of the constrained regret by the closed-form
    expression of Eq. (24):  K = lambda / sqrt(2 pi) * sqrt(c^T Sigma c).
    Returns (K, c)."""
    c = constraint_gradient(theta)
    return float(lam / np.sqrt(2 * np.pi) * np.sqrt(c @ Sigma @ c)), c


def leading_constant(theta_star, Sigma, nsamp=1000, eps=1e-3, seed=0,
                     return_samples=False):
    """Leading constant K by direct Monte Carlo, without the formula.

    Idea: to first order the regret is proportional to the size of the
    parameter error.  So a small error eps*Z is applied to the parameters, the
    model-based cooling time is recomputed, and the resulting loss increase is
    divided by eps.  Averaging over random error directions Z ~ N(0, Sigma)
    gives K, since E[R_n] = K / sqrt(n) for an error of covariance Sigma / n.
    Truth and model are the same here (the model at theta_star), so that only
    the kink of the loss is tested.  Returns (K, standard error[, samples])."""
    rng = np.random.default_rng([int(seed), 999_999])
    tc0 = tc_star('model', theta_star)
    L0 = penalized_loss(tc0, 'model', theta_star)
    Z = rng.multivariate_normal(np.zeros(len(theta_star)), Sigma, size=nsamp)
    vals = []
    for z in Z:
        tc = tc_star('model', theta_star + eps * z)             # recommendation with a small error
        if tc != tc:
            continue
        v = (penalized_loss(tc, 'model', theta_star) - L0) / eps   # loss increase per unit error
        vals.append(max(v, 0.0))
    vals = np.array(vals)
    K = float(np.mean(vals)) if len(vals) else np.nan
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
    return (K, se, vals) if return_samples else (K, se)


def mc_regret_samples(design, n, theta_star, Sigma, nmc=200, tc_true=None, seed=0):
    """Monte Carlo regret under STRUCTURAL ERROR at n replicates (markers of
    Figure 13).  The estimate is drawn from N(theta*, Sigma / n) with the
    sandwich covariance; each draw gives a recommended cooling time whose
    regret is evaluated exactly on the TRUE process.  Returns the samples."""
    rng = _rng(seed, n)
    TH = rng.multivariate_normal(theta_star, Sigma / n, size=nmc)
    out = []
    for th in TH:
        tc = tc_star('model', th)
        out.append(np.nan if tc != tc else regret(tc, tc_true=tc_true))
    return np.array(out, float)


def mc_regret_ws_samples(theta_ws, Sigma, n, nmc=300, seed=0):
    """Monte Carlo regret in the WELL-SPECIFIED control at n replicates
    (markers of Figure 12).  Here the data-generating process is the reduced
    model itself at theta_ws, so the bias floor is zero by construction while
    the constraint, and with it the kink of the loss, is kept.  This isolates
    the 1/sqrt(n) rate of Eq. (24).  Returns the samples."""
    rng = _rng(seed, n)
    tc0 = tc_star('model', theta_ws)
    L0 = penalized_loss(tc0, 'model', theta_ws)
    TH = rng.multivariate_normal(theta_ws, Sigma / n, size=nmc)
    out = []
    for th in TH:
        tc = tc_star('model', th)
        out.append(np.nan if tc != tc else penalized_loss(tc, 'model', theta_ws) - L0)
    return np.array(out, float)
