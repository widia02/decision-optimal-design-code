"""
CS3: the four budget-matched workflows ("arms") of the crystallization case
(manuscript Section 3.4, "Budget-matched sequential evaluation"; protocol in
Section 3.1).

Every arm identifies the same misspecified model from its own noisy
experiments, then recommends a cooling time.  The budget is N = 8
identification conditions with NREP replicate batches each (the oracle uses
5); the sequential arms spend n0 = 3 of them on screening.  A condition is a
pair (seed loading [g/L], linear cooling rate [deg C/min]).

  (a) one-shot D-optimal     the 8-condition D-optimal design at the nominal
                             parameters; fit; decide.
  (b) sequential D-optimal   3 screening conditions -> fit -> 5 further
                             conditions D-optimal at the fitted parameters ->
                             fit ALL data at face value -> decide.  (The
                             classical adaptive workflow.)
  (c) sequential decision-   the same 3 screening conditions -> fit ->
      oriented               provisional optimum -> 3 conditions at the
                             OPERATING seed loading, at cooling rates around
                             the provisional optimum -> refit WITHOUT the
                             screening data -> updated optimum -> 2 more
                             conditions -> final fit -> decide.
  (d) oracle                 5 conditions at the operating seed loading around
                             the TRUE optimal cooling rate; a reference that
                             needs knowledge nobody has.

HOW ARM (c) IMPLEMENTS ALGORITHM 2 IN THIS CASE
  Step 3 (decision-oriented design).  The bias term R_inf of the extended
    criterion (Eq. 16) has its minimum at the operating condition itself
    (Figure 10, lower map; computed by make_landscape.py).  A placement rule
    therefore replaces the per-repetition criterion search: the second-stage
    conditions go to the operating seed loading, at rates bracketing the
    current estimate of the optimal rate.
  Step 4 (data reuse).  The screening design lies entirely in the low-seed
    region, where primary nucleation, the mechanism missing from the model,
    dominates.  The screening data are therefore dropped from the refits as a
    whole.

Every arm returns (theta_hat, tc_hat, design, info): the fitted parameters,
the recommended cooling time, the conditions used in the final fit, and the
fit diagnostics and intermediate quantities, which run_mc.py stores.
"""
import itertools
import numpy as np

from .physics import THETA_NOM
from .measure import noisy_data, fit_full, condition_fim
from .decision import tc_star, CSEED_OP, DT

# Candidate conditions for the D-optimal designs: a grid of the continuous
# design space [0.5, 3] g/L x [0.067, 0.33] deg C/min.
CS_GRID = [0.5, 1.0, 2.0, 3.0]                     # seed loadings [g/L]
RT_GRID = [0.067, 0.11, 0.17, 0.25, 0.33]          # cooling rates [deg C/min]
CANDIDATES = [(c, r) for c in CS_GRID for r in RT_GRID]
RATE_LO, RATE_HI = 0.067, 0.33                     # admissible cooling rates [deg C/min]

# Screening design shared by arms (b) and (c): near-D-optimal and spanning two
# seed loadings.  (The exhaustive 3-point D-optimum uses three rates at
# 0.5 g/L; this design is within 0.5 nats of it in log det, see
# make_landscape.py, anchor_stats.)
SCREEN = [(0.5, 0.33), (0.5, 0.067), (1.0, 0.067)]
FALLBACK_RATE = 0.25                               # used only if no provisional optimum exists

# "Rate ladders": multiples of the current estimate of the optimal cooling
# rate at which the operating-loading conditions are placed.
LADDER_C1 = [0.75, 1.00, 1.35]                     # arm (c), first round (3 conditions)
LADDER_C2 = [0.85, 1.20]                           # arm (c), second round (2 conditions)
LADDER_ORACLE = [0.75, 0.90, 1.00, 1.15, 1.35]     # arm (d), around the true optimum


def fim_table(theta):
    """Fisher information of every candidate condition at `theta`.  Information
    is additive, so the information of any design is a sum of these."""
    return {c: condition_fim(c, theta) for c in CANDIDATES}


def d_optimal(k, theta, fixed=(), fim_cache=None):
    """Best k-condition D-optimal design at `theta`: the k distinct candidates
    that maximize the determinant of the Fisher information (exhaustive
    search), in addition to the conditions in `fixed`, which are already
    decided.

    `fim_cache` must have been computed at the same `theta` (use fim_table);
    if None, it is computed here."""
    if fim_cache is None:
        fim_cache = fim_table(theta)
    F0 = sum((fim_cache[c] for c in fixed), np.zeros((4, 4)))   # information already collected
    best = (-np.inf, None)
    for combo in itertools.combinations(range(len(CANDIDATES)), k):
        d = [CANDIDATES[i] for i in combo]
        F = F0 + sum(fim_cache[c] for c in d)
        s = np.linalg.slogdet(F)[1]                # log det I: the D-optimal criterion
        if s > best[0]:
            best = (s, d)
    return best[1]


def at_operating(rate0, factors, lo=RATE_LO, hi=RATE_HI):
    """Conditions at the OPERATING seed loading, at cooling rates rate0 * factors.

    The rates are kept inside the admissible range.  If the estimate rate0 is
    so close to a limit that clipping would make several rates equal, the whole
    ladder is shifted inside the range instead, so that the conditions stay
    distinct."""
    f = np.asarray(factors, float)
    rates = np.clip(rate0 * f, lo, hi)
    if len(np.unique(np.round(rates, 9))) < len(f):
        r0 = rate0
        if r0 * f.max() > hi:
            r0 = hi / f.max()
        if r0 * f.min() < lo:
            r0 = lo / f.min()
        rates = np.clip(r0 * f, lo, hi)
    return [(CSEED_OP, float(r)) for r in rates]


def _diag(fr):
    """The fit diagnostics that are stored with every repetition."""
    return {k: fr[k] for k in ('cost', 'status', 'nfev', 'optimality',
                               'start', 'cost_spread', 'converged')}


def _rate_from(tc, fallback):
    """Cooling rate that corresponds to a cooling time (fallback if undefined)."""
    return DT / tc if tc == tc else fallback


# =============================================================================
# THE FOUR ARMS
# =============================================================================
def arm_a_oneshot_dopt(rng, fim_nom=None):
    """Arm (a): one-shot D-optimal."""
    d = d_optimal(8, THETA_NOM, fim_cache=fim_nom)     # all 8 conditions at the nominal parameters
    fr = fit_full(d, noisy_data(d, rng))               # run the experiments, fit the model
    tc = tc_star('model', fr['x'])                     # model-based recommendation, Eq. (33)
    return fr['x'], tc, d, {'fit': _diag(fr)}


def arm_b_sequential_dopt(rng, fim_nom=None):
    """Arm (b): sequential D-optimal; all data fitted at face value."""
    y0 = noisy_data(SCREEN, rng)                       # screening experiments
    f0 = fit_full(SCREEN, y0)
    th0 = f0['x']                                      # screening fit
    # second stage: D-optimal at the screening fit, given the screening design
    d2 = d_optimal(5, th0, fixed=SCREEN, fim_cache=fim_table(th0))
    d = SCREEN + d2
    y = np.concatenate([y0, noisy_data(d2, rng)])
    fr = fit_full(d, y, theta0=th0)                    # final fit: screening data included
    tc = tc_star('model', fr['x'])
    return fr['x'], tc, d, {'fit_screen': _diag(f0), 'theta_screen': th0.tolist(),
                            'stage2': d2, 'fit': _diag(fr)}


def arm_c_sequential_decopt(rng, fim_nom=None):
    """Arm (c): sequential decision-oriented (Algorithm 2; see the module
    docstring for how its steps are implemented in this case)."""
    # Step 1, screening: the same design as arm (b).
    f0 = fit_full(SCREEN, noisy_data(SCREEN, rng))
    # Step 2: the screening fit gives a provisional optimum of the decision
    # problem, i.e. a provisional operating cooling rate.
    tc0 = tc_star('model', f0['x'])
    r0 = _rate_from(tc0, FALLBACK_RATE)

    # Step 3, round 1: three conditions at the operating seed loading, at
    # rates bracketing the provisional optimum.
    d1 = at_operating(r0, LADDER_C1)
    y1 = noisy_data(d1, rng)
    # Step 4, refit: only the new data; the screening data are dropped.
    f1 = fit_full(d1, y1, theta0=f0['x'])
    tc1 = tc_star('model', f1['x'])                    # updated optimum
    r1 = _rate_from(tc1, r0)

    # Round 2: two more conditions around the updated optimum, final fit, decision.
    d2 = at_operating(r1, LADDER_C2)
    y2 = noisy_data(d2, rng)
    fr = fit_full(d1 + d2, np.concatenate([y1, y2]), theta0=f1['x'])
    tc = tc_star('model', fr['x'])
    return fr['x'], tc, d1 + d2, {
        'fit_screen': _diag(f0), 'theta_screen': f0['x'].tolist(),
        'tc_provisional': [float(tc0), float(tc1)],
        'rate_provisional': [float(r0), float(r1)],
        'fit_round1': _diag(f1), 'fit': _diag(fr)}


def arm_d_oracle(rng, fim_nom=None, tc_true=None):
    """Arm (d): oracle.  The TRUE optimal cooling time enters the design only;
    the campaign is noisy and the misspecified model is fitted as in the other
    arms, so the regret is not zero."""
    if tc_true is None:
        tc_true = tc_star('true')
    d = at_operating(DT / tc_true, LADDER_ORACLE)
    fr = fit_full(d, noisy_data(d, rng))
    tc = tc_star('model', fr['x'])
    return fr['x'], tc, d, {'fit': _diag(fr)}


ARMS = {
    'a_oneshot_dopt':      arm_a_oneshot_dopt,
    'b_sequential_dopt':   arm_b_sequential_dopt,
    'c_sequential_decopt': arm_c_sequential_decopt,
    'd_oracle':            arm_d_oracle,
}


def fixed_designs(tc_true=None):
    """The three fixed (data-independent) reference designs used for the
    noise-free analyses of Figures 11 and 13: the one-shot D-optimal design,
    the screening design completed by five D-optimal conditions (both computed
    at the nominal parameters), and the operating-condition design of the
    oracle."""
    if tc_true is None:
        tc_true = tc_star('true')
    fim_nom = fim_table(THETA_NOM)
    return {
        'a_oneshot_dopt': d_optimal(8, THETA_NOM, fim_cache=fim_nom),
        'b_screen_plus_dopt5': SCREEN + d_optimal(5, THETA_NOM, fixed=SCREEN,
                                                  fim_cache=fim_nom),
        'd_oracle': at_operating(DT / tc_true, LADDER_ORACLE),
    }
