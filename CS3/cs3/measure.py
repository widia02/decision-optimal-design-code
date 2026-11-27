"""
CS3 measurements, parameter fitting and Fisher information (manuscript
Section 3.4, "Decision and measurements").

WHAT IS MEASURED
----------------
The measurements imitate what a crystallization laboratory actually has
(Table 5).  Every identification batch gives 9 numbers:
  * 6 concentration samples along the batch          (noise sigma_C = 0.01 g/g)
  * 2 endpoint sizes from laser diffraction, both VOLUME-weighted:
        D32 = mu3 / mu2 (Sauter mean),  D43 = mu4 / mu3   (noise sigma_D = 2 um)
  * the endpoint nucleated mass fraction M_frac        (noise sigma_M = 0.005)
There are no number-weighted size data.  This matters: the nuclei carry only a
few percent of the crystal volume, so volume-weighted sizes hardly see them,
and the nucleation kinetics become the poorly determined part of the
identification problem.

One "condition" of a design is a pair (seed loading [g/L], linear cooling rate
[deg C/min]); a design is a list of conditions; NREP replicate batches are run
at each condition.

A NOTE ON THE FITTING NUMERICS
------------------------------
The model is an ODE system solved numerically, so its output carries a small
integration error.  Two settings have to match:
  * A least-squares solver that estimates derivatives with a very small
    finite-difference step would differentiate the integration error instead
    of the model and stop far from the minimum.  The fit therefore uses a
    relative step of 1e-5, well inside the range where the model is locally
    linear.
  * The integration error itself must be far below the effect of that step.
    The ODE tolerances (ODE_RTOL = 1e-10, ODE_ATOL = 1e-13, set and justified
    in cs3/physics.py) are five orders below it.
In addition, the termination tolerances of the fit are tight and several
starting points are used.  Every fit returns its diagnostics, and the drivers
store them, so that a fit that did not converge cannot go unnoticed.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from .physics import (_rhs_true, _rhs_model, seed_moments, cstar,
                      T_START, T_END, HOLD, THETA_NOM, ODE_RTOL, ODE_ATOL)

# Measurement noise (standard deviation of ONE replicate batch), Table 5.
SIG_C, SIG_D, SIG_M = 0.01, 2.0, 0.005
NREP = 20          # replicate batches per condition (n in the manuscript)
NOBS = 9           # observations per batch: 6 concentrations + D32 + D43 + M_frac

# ---- settings of the least-squares fit (see the note above)
FIT_DIFF_STEP = 1e-5     # relative finite-difference step of the Jacobian
FIT_MAX_NFEV = 2000      # maximum number of model evaluations
FIT_TOL = 1e-12          # termination tolerances (xtol = ftol = gtol)
FIT_NSTARTS = 3          # number of starting points
# Deterministic perturbations of the first starting point, in the order
# (ln kg, g, ln ks, bs); they define the additional starting points.
FIT_PERTURB = [np.array([0.5, 0.15, 0.5, 0.4]),
               np.array([-0.5, -0.15, -0.5, -0.4]),
               np.array([0.5, 0.15, -0.5, -0.4]),
               np.array([-0.5, -0.15, 0.5, 0.4])]


def run_condition(Cseed, rate, system='true', theta=None):
    """Noise-free measurements of ONE batch at seed loading `Cseed` [g/L] and
    linear cooling rate `rate` [deg C/min], on the true process or the model.

    Returns the 9 observations [c_1..c_6, D32, D43, M_frac], or None if the
    integration fails."""
    tcool = (T_START - T_END) / rate               # cooling time [min] from the rate
    tt = tcool + HOLD                              # total batch time
    ms0 = seed_moments(Cseed)
    y0 = np.concatenate([ms0, np.zeros(5), [cstar(T_START)], [0, 0]])
    rhs = ((lambda t, y: _rhs_true(t, y, tcool, 1.0)) if system == 'true'
           else (lambda t, y: _rhs_model(t, y, tcool, 1.0, theta)))
    mt = np.linspace(tcool * 0.3, tt * 0.999, 6)   # the six concentration sampling times
    te = np.unique(np.clip(np.sort(np.concatenate([mt, [tt]])), 0, tt))
    sol = solve_ivp(rhs, [0, tt], y0, method='LSODA', rtol=ODE_RTOL, atol=ODE_ATOL,
                    t_eval=te)
    if not sol.success:
        return None
    cv = np.interp(mt, sol.t, sol.y[10])           # concentration samples
    ms, mn = sol.y[:5, -1], sol.y[5:10, -1]        # endpoint moments: seed, nucleated
    mu = ms + mn                                   # moments of the whole population
    D32 = mu[3] / max(mu[2], 1e-30)                # Sauter mean diameter
    D43 = mu[4] / max(mu[3], 1e-30)                # volume-weighted mean diameter
    Mfrac = mn[3] / max(ms[3] + mn[3], 1e-30)      # nucleated mass fraction
    return np.concatenate([cv, [D32, D43, Mfrac]])


def measurement(design, system='true', theta=None):
    """Noise-free measurements of a whole design: the observations of all its
    conditions in one vector (9 per condition).  None if a simulation fails."""
    out = []
    for (Cs, rate) in design:
        r = run_condition(Cs, rate, system=system, theta=theta)
        if r is None:
            return None
        out.append(r)
    return np.concatenate(out)


def weights(design):
    """Noise standard deviation of every observation of a design (one
    replicate).  Dividing residuals by these makes concentrations, sizes and
    mass fractions comparable (weighted least squares)."""
    w = []
    for _ in design:
        w += [SIG_C] * 6 + [SIG_D, SIG_D, SIG_M]
    return np.array(w)


def noisy_data(design, rng, nrep=NREP):
    """Simulate the experiments of a design on the TRUE process.

    nrep replicate batches are run at every condition.  Only the replicate
    MEANS enter the fit, and the mean of nrep measurements has the noise
    sigma / sqrt(nrep); the means are therefore drawn directly."""
    y = measurement(design, 'true')
    if y is None:
        return None
    return y + rng.normal(0, weights(design) / np.sqrt(nrep))


def _starts(theta0, nstarts):
    """Starting points of a fit: theta0 (if given), the nominal parameters,
    then fixed perturbations of the first one.  Deterministic, so a fit gives
    the same result every time."""
    out = []
    if theta0 is not None:
        out.append(np.asarray(theta0, float).copy())
    if theta0 is None or np.max(np.abs(np.asarray(theta0) - THETA_NOM)) > 1e-9:
        out.append(THETA_NOM.copy())
    k = 0
    base = out[0]
    while len(out) < max(nstarts, 1) and k < len(FIT_PERTURB):
        out.append(base + FIT_PERTURB[k])
        k += 1
    return out[:max(nstarts, 1)]


def fit_full(design, data, theta0=None, w=None, nstarts=None):
    """Fit the (misspecified) model to data by weighted least squares.

    With independent Gaussian measurement errors of known standard deviation,
    weighted least squares IS the maximum likelihood estimate (Section 3.1).
    The fit is started from several points and the best result is kept.

    Returns a dict:
      x          fitted parameters (ln kg, g, ln ks, bs)
      cost       0.5 * sum of squared weighted residuals at the optimum
      status, nfev, optimality   solver diagnostics (status > 0 = converged)
      start      index of the starting point that won
      costs      final cost from every starting point
      cost_spread   worst minus best cost over the starting points (large values
                    indicate local minima)
      converged  True if the winning run converged

    Lack-of-fit statistic: the residuals are weighted with the one-replicate
    noise, and the data are means of NREP replicates, so the chi-square
    statistic of the fit is 2 * NREP * cost, with (number of observations - 4)
    degrees of freedom.  tables.py reports it.
    """
    if data is None:
        raise ValueError('fit_full: no data (simulation failure)')
    if w is None:
        w = weights(design)
    nstarts = FIT_NSTARTS if nstarts is None else nstarts

    def resid(th):
        # weighted residuals (model minus data) / noise
        ym = measurement(design, 'model', th)
        if ym is None:
            return np.full(len(data), 1e3)         # failed simulation: large penalty
        return (ym - data) / w

    best, costs = None, []
    for i, x0 in enumerate(_starts(theta0, nstarts)):
        try:
            r = least_squares(resid, x0, method='lm', max_nfev=FIT_MAX_NFEV,
                              xtol=FIT_TOL, ftol=FIT_TOL, gtol=FIT_TOL,
                              diff_step=FIT_DIFF_STEP)
        except Exception:
            costs.append(np.inf)
            continue
        costs.append(float(r.cost))
        if best is None or r.cost < best[1].cost:
            best = (i, r)
    if best is None:
        raise RuntimeError('fit_full: all starts failed')
    i, r = best
    return {'x': r.x, 'cost': float(r.cost), 'status': int(r.status),
            'nfev': int(r.nfev), 'optimality': float(r.optimality),
            'start': int(i), 'costs': costs,
            'cost_spread': float(max(c for c in costs if c < np.inf) - r.cost),
            'converged': bool(r.status > 0)}


def pseudo_true_full(design, theta0=None, nstarts=None):
    """Pseudo-true parameters theta*(xi) of a design, Eq. (12).

    A model with a missing mechanism has no "true" parameters.  With unlimited
    replication, its fit converges to the parameters that reproduce the true
    response best AT THE DESIGN POINTS.  They are obtained by fitting the model
    to the NOISE-FREE true response.  The result depends on the design: the
    lumped nucleation parameters absorb whatever primary nucleation occurs at
    the conditions of the design.  Returns the dict of fit_full."""
    return fit_full(design, measurement(design, 'true'), theta0=theta0,
                    nstarts=nstarts)


def condition_fim(cond, theta, eps=1e-4):
    """Fisher information contributed by ONE replicate batch at one condition.

    The Fisher information measures how much the data can tell about the
    parameters.  For Gaussian errors it is  S^T W S,  where S holds the
    sensitivities of the 9 observations to the 4 parameters (central finite
    differences below) and W = diag(1 / sigma^2) weights each observation by
    its precision.  Its inverse is the best achievable covariance of the
    estimates (per replicate)."""
    d = [cond]
    y0 = measurement(d, 'model', theta)
    if y0 is None:
        return None
    w = weights(d); Winv = 1.0 / w**2
    J = np.zeros((len(y0), len(theta)))            # sensitivity matrix S
    for k in range(len(theta)):
        tp = theta.copy(); tp[k] += eps
        tm = theta.copy(); tm[k] -= eps
        J[:, k] = (measurement(d, 'model', tp) - measurement(d, 'model', tm)) / (2 * eps)
    return J.T @ (Winv[:, None] * J)


def fisher(design, theta):
    """Fisher information I(xi, theta) of a whole design.  Information is
    additive: the sum over the conditions (one replicate each)."""
    Fs = [condition_fim(c, theta) for c in design]
    if any(F is None for F in Fs):
        return None
    return sum(Fs)
