"""
CS3 process model: seeded batch cooling crystallization by the method of
moments (manuscript Section 3.4, "Process and missing mechanism").

TWO SYSTEMS LIVE IN THIS FILE
-----------------------------
  system = 'true'    the real process ("nature"): crystal growth, secondary
                     nucleation AND primary nucleation, each with Arrhenius
                     temperature dependence, Eq. (31).  It generates the data
                     and scores every decision.
  system = 'model'   what the engineer fits: growth and secondary nucleation
                     only, with the temperature dependence lumped into the
                     prefactors, Eq. (32).  Primary nucleation is MISSING from
                     the model altogether; this is the structural error.

Why the missing mechanism matters (Figure 9): primary nucleation has the
steepest dependence on supersaturation.  It produces most of the nuclei at low
seed loading and high supersaturation, which is exactly where the experiments
are the most informative about nucleation, and it still produces about 27% of
them at the operating seed loading.

METHOD OF MOMENTS
-----------------
Instead of the full crystal size distribution, only its moments are tracked:
    mu_k = integral of L^k n(L) dL ,   k = 0..4
    mu_0 ~ number of crystals, mu_1 ~ total length, mu_2 ~ total surface,
    mu_3 ~ total volume (hence mass), mu_4 is needed for the size D43.
Seed crystals (superscript s) and nucleated crystals (superscript n) are
tracked separately, so that the nucleated MASS fraction, the quality attribute
of the case study, is available directly.  With size-independent growth the
moment equations close, Eq. (30).

STATE VECTOR  y (13 entries)
  y[0:5]   mu_0..mu_4 of the seed population
  y[5:10]  mu_0..mu_4 of the nucleated population
  y[10]    solute concentration c [g solute / g solvent]
  y[11]    number of nuclei formed so far by PRIMARY nucleation
  y[12]    number of nuclei formed so far by SECONDARY nucleation
The first eleven are the states of Eq. (30); the last two only count where the
nuclei came from (Figure 9, lower part) and do not influence the process.

UNITS: lengths in micrometers, time in minutes, temperature in deg C (kelvin
inside the Arrhenius terms), moments per cm3, crystal density in g/um3.  The
mass balance treats 1 cm3 of solvent as 1 g.
"""
import numpy as np
from scipy.integrate import solve_ivp

# =============================================================================
# CONSTANTS (manuscript Table 5)
# =============================================================================
R      = 8.314          # gas constant [J/(mol K)]
RHO_C  = 1.3e-12        # crystal density [g/um^3] (= 1.3 g/cm^3)
KV     = np.pi / 6.0    # volumetric shape factor [-] (spheres)
T_START, T_END = 40.0, 20.0   # start and end temperature of the cooling [deg C]
HOLD   = 180.0          # isothermal hold after the cooling [min]
L50_SEED = 20.0         # seed size [um]: the number-mean of the lognormal seed
                        # distribution; its standard deviation is 4 um (20%)

# ---- ODE SOLVER TOLERANCES (LSODA), used by every simulation of the case study
# The tolerances are tighter than usual for a reason.  The results of this case
# pass through least-squares fits of a poorly determined ("sloppy") model: along
# its flat parameter directions, a tiny numerical error of the simulated
# measurements moves the fitted nucleation parameters, and with them the
# recommended cooling time, noticeably.  Convergence check of the bias floor
# R_inf [min] of three reference designs against the relative tolerance (the
# absolute one is 1000 times smaller in each case):
#
#     rtol       one-shot D-optimal   oracle   map cell (3 g/L, 0.17 C/min)
#     1e-6             27.04          1.293         36.6
#     1e-8             26.94          1.314         41.9
#     1e-10            26.94          1.314         42.0
#     1e-12            26.94          1.314         42.0
#
# At 1e-10 all reported numbers are converged to the digits shown; the cost is
# about 1.8 times that of 1e-6.  The finite-difference steps used on top of the
# simulations (1e-5 relative in the fits, 1e-4 and 1e-3 absolute for the
# sensitivities) are many orders above this integration error.
ODE_RTOL = 1e-10        # relative tolerance
ODE_ATOL = 1e-13        # absolute tolerance

# ---- TRUE kinetics, Eq. (31):  rate = prefactor * exp(-E / RT) * sigma^order
KG, EG, GEXP = 1.2e4, 20000.0, 1.5      # growth:               G  = KG e^{-EG/RT} sigma^g      [um/min]
KS, ES, BS   = 5e-2, 28000.0, 2.0       # secondary nucleation: Bs = KS e^{-ES/RT} sigma^bs mu3
KP, EP, BP   = 5e16, 65000.0, 4.5       # primary nucleation:   Bp = KP e^{-EP/RT} sigma^bp
#                                         (the mechanism MISSING from the model)

# ---- NOMINAL MODEL PARAMETERS  theta = (ln kg, g, ln ks, bs), Eq. (32)
# The model has no temperature dependence.  As a prior guess, the true
# Arrhenius terms of growth and secondary nucleation are evaluated at the
# mid-range temperature of 30 deg C.  The locally optimal designs are computed
# at this vector.
T_NOM_K = 303.15
LOG_KG_NOM = np.log(KG * np.exp(-EG / (R * T_NOM_K)))
LOG_KS_NOM = np.log(KS * np.exp(-ES / (R * T_NOM_K)))
THETA_NOM  = np.array([LOG_KG_NOM, GEXP, LOG_KS_NOM, BS])


def cstar(TC):
    """Solubility c*(T) [g solute / g solvent], T in deg C (Section 3.4)."""
    return 0.100 + 0.0030 * TC + 0.000050 * TC**2


def seed_moments(C, L50=L50_SEED, sLf=0.2):
    """Moments mu_0..mu_4 of the seed charge for a seed loading C [g/L].

    The seed has a lognormal size distribution with number-mean L50 and
    standard deviation sLf * L50.  For a lognormal distribution the k-th
    moment per crystal is E[L^k] = exp(k m + k^2 s^2 / 2), with m and s the
    mean and standard deviation of ln L.  The number of crystals N0 follows
    from the seed mass: mass = density * shape factor * mu_3."""
    sL = L50 * sLf
    CV = sL / L50                                  # coefficient of variation
    sl = np.sqrt(np.log(1 + CV**2))                # standard deviation of ln L
    ml = np.log(L50) - sl**2 / 2                   # mean of ln L
    E = lambda k: np.exp(k * ml + k**2 * sl**2 / 2)   # E[L^k] of one crystal
    mu3 = C * 1e-3 / (RHO_C * KV)                  # third moment from the seed mass (g/L -> g/cm3)
    N0 = mu3 / E(3)                                # number of seed crystals
    return np.array([N0, N0 * E(1), N0 * E(2), mu3, N0 * E(4)])


def Tprofile(t, tcool, beta):
    """Temperature [deg C] at time t: cooling from T_START to T_END in tcool
    minutes, then held at T_END.  beta = 1 is LINEAR cooling, the only profile
    used in the manuscript; other values give convex/concave profiles."""
    if t >= tcool:
        return T_END
    return T_START - (T_START - T_END) * (min(t, tcool) / tcool)**beta


def _rhs_true(t, y, tcool, beta):
    """Right-hand side of the moment equations for the TRUE process,
    Eqs. (30) and (31)."""
    ms, mn, c = y[:5], y[5:10], y[10]              # seed moments, nucleated moments, concentration
    TC = Tprofile(t, tcool, beta); TK = TC + 273.15
    # relative supersaturation sigma = (c - c*) / c*, never negative
    cst = cstar(TC); sig = max(0.0, (c - cst) / cst); mu3t = ms[3] + mn[3]
    G  = KG * np.exp(-EG / (R * TK)) * sig**GEXP              # growth rate, Eq. (31)
    Bp = KP * np.exp(-EP / (R * TK)) * sig**BP                # primary nucleation, Eq. (31)
    Bs = KS * np.exp(-ES / (R * TK)) * sig**BS * mu3t         # secondary nucleation, Eq. (31)
    # Eq. (30): d(mu_k)/dt = k G mu_(k-1).  The number of seed crystals does not
    # change; nuclei are born into the nucleated population at rate B = Bp + Bs.
    dms = np.array([0., G*ms[0], 2*G*ms[1], 3*G*ms[2], 4*G*ms[3]])
    dmn = np.array([max(0., Bp + Bs), G*mn[0], 2*G*mn[1], 3*G*mn[2], 4*G*mn[3]])
    # solute mass balance: what the crystals gain, the solution loses
    dc  = -3 * KV * RHO_C * G * (ms[2] + mn[2])
    return np.concatenate([dms, dmn, [dc], [Bp], [Bs]])       # last two: nuclei counters


def _rhs_model(t, y, tcool, beta, th):
    """Right-hand side for the engineer's MODEL, Eq. (32):
    G_m = exp(th[0]) sigma^th[1],  B_m = exp(th[2]) sigma^th[3] mu_3.
    No primary nucleation, no temperature dependence of the rate constants."""
    ms, mn, c = y[:5], y[5:10], y[10]
    TC = Tprofile(t, tcool, beta)
    cst = cstar(TC); sig = max(0.0, (c - cst) / cst); mu3t = ms[3] + mn[3]
    G  = np.exp(th[0]) * sig**th[1]                           # Eq. (32)
    Bs = np.exp(th[2]) * sig**th[3] * mu3t                    # Eq. (32)
    dms = np.array([0., G*ms[0], 2*G*ms[1], 3*G*ms[2], 4*G*ms[3]])
    dmn = np.array([max(0., Bs), G*mn[0], 2*G*mn[1], 3*G*mn[2], 4*G*mn[3]])
    dc  = -3 * KV * RHO_C * G * (ms[2] + mn[2])
    return np.concatenate([dms, dmn, [dc], [0.], [Bs]])


def simulate(tcool, beta, C, system='true', theta=None, rtol=ODE_RTOL, atol=ODE_ATOL):
    """Simulate one batch and return its endpoint quality.

    tcool   cooling time from 40 to 20 deg C [min] (followed by the hold)
    beta    cooling-profile exponent (1 = linear)
    C       seed loading [g/L]
    system  'true' (real process) or 'model' (with parameters `theta`)

    The solution starts saturated at the initial temperature.  Returns None if
    the integration fails, otherwise a dict with
      Mfrac   nucleated mass fraction mu3_n / (mu3_s + mu3_n)  (the constrained
              quality attribute, Eq. 33)
      Lmean   mean crystal size [um], cube root of the mean crystal volume
      Nfrac   number of nuclei per seed crystal
      ttotal  total batch time tcool + HOLD [min]
      ms, mn  final moments of the seed and nucleated populations
      primN, secN  nuclei formed by the primary and the secondary channel
    """
    ms0 = seed_moments(C)
    y0 = np.concatenate([ms0, np.zeros(5), [cstar(T_START)], [0, 0]])
    tt = tcool + HOLD
    if system == 'true':
        rhs = lambda t, y: _rhs_true(t, y, tcool, beta)
    else:
        rhs = lambda t, y: _rhs_model(t, y, tcool, beta, theta)
    sol = solve_ivp(rhs, [0, tt], y0, method='LSODA', rtol=rtol, atol=atol)
    if not sol.success:
        return None
    ms, mn = sol.y[:5, -1], sol.y[5:10, -1]
    mu = ms + mn
    Lmean = (mu[3] / max(mu[0], 1e-30))**(1.0/3.0)
    Mfrac = mn[3] / max(ms[3] + mn[3], 1e-30)
    Nfrac = mn[0] / ms0[0]
    return {'Lmean': Lmean, 'Mfrac': Mfrac, 'Nfrac': Nfrac, 'ttotal': tt,
            'ms': ms, 'mn': mn, 'primN': sol.y[11, -1], 'secN': sol.y[12, -1]}


def sigma_trajectory(tcool, beta, C, system='true', theta=None, n=400):
    """Time, temperature and supersaturation profiles of one batch, for the
    upper part of Figure 9.  Returns (t, T, sigma) arrays of length n."""
    ms0 = seed_moments(C)
    y0 = np.concatenate([ms0, np.zeros(5), [cstar(T_START)], [0, 0]])
    tt = tcool + HOLD
    rhs = ((lambda t, y: _rhs_true(t, y, tcool, beta)) if system == 'true'
           else (lambda t, y: _rhs_model(t, y, tcool, beta, theta)))
    sol = solve_ivp(rhs, [0, tt], y0, method='LSODA', rtol=ODE_RTOL, atol=ODE_ATOL,
                    t_eval=np.linspace(0, tt, n))
    c = sol.y[10]; TC = np.array([Tprofile(t, tcool, beta) for t in sol.t])
    sig = np.maximum(0, (c - cstar(TC)) / cstar(TC))
    return sol.t, TC, sig
