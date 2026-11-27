"""
CS3 decision problem, penalized loss and regret (manuscript Section 3.4,
"Decision and measurements"; theory in Section 2.7).

THE DECISION, Eq. (33)
----------------------
    minimize   t_cool + t_hold                 (total batch time)
    subject to M_frac(t_cool) <= 5%            (specification on the fines)

at the operating seed loading of 2 g/L with linear cooling.  The decision
variable is the cooling time t_cool alone.  Faster cooling means higher
supersaturation and more nucleation, so M_frac DECREASES monotonically with the
cooling time.  The optimum therefore lies exactly ON the constraint: it is the
fastest cooling that still meets the specification,

    t_cool*(theta) = the cooling time at which M_frac(t_cool; theta) = 5% .

This is the constraint-active optimum of Eq. (19).  The decision is governed by
where the model places the nucleation boundary.

HOW A RECOMMENDATION IS SCORED: EXACT PENALTY, Eq. (20), AND REGRET, Eq. (21)
-----------------------------------------------------------------------------
A fitted model can recommend a cooling time that violates the specification on
the true process.  The loss must therefore price violation as well:

    L(t_cool) = batch time + lambda * max(0, M_frac - 5%)            Eq. (20)

With a penalty weight lambda larger than the KKT multiplier mu* of the true
problem, minimizing L gives exactly the constrained optimum (a standard result
for exact-penalty functions), and the regret

    R = L(recommended t_cool) - L(true optimal t_cool)  >= 0          Eq. (21)

is measured in minutes of batch time.  Cooling too slowly costs the wasted
minutes; cooling too fast saves minutes but pays lambda per unit of violation.
"""
import numpy as np
from scipy.optimize import brentq
from .physics import simulate, T_START, T_END, HOLD

CSEED_OP = 2.0      # operating seed loading [g/L]
MFRAC_MAX = 0.05    # specification: nucleated mass fraction <= 5%
BETA = 1.0          # cooling-profile exponent: 1 = linear cooling
TC_LO, TC_HI = 40.0, 480.0     # admissible range of the cooling time [min]
DT = T_START - T_END           # temperature drop of the cooling [K]; rate = DT / t_cool


def mfrac_at(tcool, system='true', theta=None):
    """Nucleated mass fraction at the end of a batch with cooling time `tcool`
    at the operating seed loading, on the true process or as predicted by the
    model with parameters `theta`.  NaN if the simulation fails."""
    r = simulate(tcool, BETA, CSEED_OP, system, theta)
    return np.nan if r is None else r['Mfrac']


def tc_star(system='true', theta=None):
    """Optimal cooling time of Eq. (33): the fastest cooling that meets the
    specification.  With system='true' this is the true optimum (79.2 min);
    with system='model' it is the model-based recommendation u*(theta), Eq. (1).

    Because M_frac decreases monotonically with the cooling time, the optimum
    is the root of  M_frac(t_cool) - 5% = 0, found by a bracketing root finder.

    Two degenerate cases have to be resolved rather than returned as "no
    answer", because the engineer still has to run a batch:
      * the model never reaches the specification, even at the fastest
        admissible cooling: no constraint binds, and minimizing the batch time
        sends the recommendation to the fast bound TC_LO;
      * the model violates the specification even at the slowest admissible
        cooling: no feasible policy exists, and the best effort is the slow
        bound TC_HI.
    Both give a large but finite regret.  (Neither occurred in the evaluations
    of the manuscript.)"""
    f = lambda tc: mfrac_at(tc, system, theta) - MFRAC_MAX     # constraint function h of Eq. (19)
    try:
        return brentq(f, TC_LO, TC_HI)
    except (ValueError, RuntimeError):                         # no sign change in the range
        m_lo = mfrac_at(TC_LO, system, theta)
        if m_lo != m_lo:
            return np.nan                 # simulation failure: genuinely undefined
        return TC_LO if m_lo < MFRAC_MAX else TC_HI


def batch_time(tcool):
    """Total batch time [min]: the objective phi of Eq. (33)."""
    return tcool + HOLD


def evaluate_on_true(tcool):
    """What a recommended cooling time actually delivers on the TRUE process:
    nucleated mass fraction, mean size, batch time, and whether the
    specification is met."""
    r = simulate(tcool, BETA, CSEED_OP, 'true')
    if r is None:
        return {'Mfrac': np.nan, 'Lmean': np.nan, 'ttotal': batch_time(tcool),
                'feasible': False}
    return {'Mfrac': r['Mfrac'], 'Lmean': r['Lmean'],
            'ttotal': r['ttotal'],
            'feasible': r['Mfrac'] <= MFRAC_MAX + 1e-9}


# Penalty weight lambda of the exact-penalty loss, Eq. (20).  It must exceed
# the KKT multiplier mu* of the true problem (2388, see optimal_multiplier);
# otherwise an infeasible but fast recommendation could score better than the
# true optimum and the regret could become negative.
LAMBDA_M = 6000.0


def optimal_multiplier(system='true', theta=None, h=1.0):
    """KKT multiplier mu* of the active constraint (Section 2.7).

    At the constrained optimum the gradient of the cost is balanced by the
    constraint: d(batch time)/d(t_cool) = 1 = -mu* dM_frac/d(t_cool), hence
    mu* = -1 / (dM_frac/dt_cool), evaluated by a central difference.  It is the
    price of the specification: the minutes of batch time that one unit of
    M_frac is worth.  Used to verify LAMBDA_M > mu*."""
    tc = tc_star(system, theta)
    if tc != tc:
        return np.nan
    dM = (mfrac_at(tc + h, system, theta) - mfrac_at(tc - h, system, theta)) / (2 * h)
    return -1.0 / dM if dM != 0 else np.inf


def penalized_loss(tcool, system='true', theta=None, lam=LAMBDA_M):
    """Exact-penalty loss L, Eq. (20): batch time plus lambda times the
    violation of the specification.  Use system='true' to score a
    recommendation on the real process."""
    if tcool != tcool:
        return np.nan
    m = mfrac_at(tcool, system, theta)
    return batch_time(tcool) + lam * max(0.0, m - MFRAC_MAX)


def regret(tcool_hat, lam=LAMBDA_M, tc_true=None):
    """Decision regret, Eq. (21), in minutes: the penalized loss of the
    recommended cooling time minus that of the true optimum, both evaluated on
    the TRUE process."""
    if tc_true is None:
        tc_true = tc_star('true')
    if tcool_hat != tcool_hat:
        return np.nan
    return (penalized_loss(tcool_hat, 'true', None, lam)
            - penalized_loss(tc_true, 'true', None, lam))
