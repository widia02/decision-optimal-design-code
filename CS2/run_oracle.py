#!/usr/bin/env python3
"""
CS2, part 1: designs computed WITH THE TRUE RESPONSE KNOWN (manuscript
Section 3.3, "Designs with the true response known").

    python run_oracle.py --workers 4

PURPOSE.  Before asking whether the mismatch can be found from data (part 2,
run_sequential.py), this part isolates the mechanism: if the designer knew the
true response, where would each criterion place four experiments, and what
would the model fitted to those experiments recommend?

WHAT IS COMPUTED
  * the true optimum of the process (Table 1);
  * the D-optimal four-temperature design (maximum det of the Fisher
    information at the nominal parameters);
  * the decision-optimal four-temperature design (minimum of the extended
    criterion, Eq. 16, with the bias and variance terms evaluated exactly
    from the true response);
  * for each design: the pseudo-true parameters (Eq. 12) with sandwich 95%
    confidence intervals, the operating point the fitted model recommends and
    what it delivers on the true process, the bias floor R_inf (Eq. 14), and
    the expected regret against the number of replicates (Eq. 15) together
    with a Monte Carlo check.

WHERE IT GOES IN THE MANUSCRIPT
  data/cs2_oracle.json  ->  Table 3, Figure 3 (Arrhenius plot), Figure 4
                            (objective landscape), Figure 5 (regret against n)

The Monte Carlo check draws the parameter estimate from its asymptotic normal
distribution and evaluates the regret of each draw exactly on the true
process.  It therefore tests the regret expansion (the step from parameter
error to regret), not the finite-sample behavior of the estimator
(Section 3.1); the latter is covered by the full pipeline of part 2.
"""
import argparse, time
import numpy as np
from itertools import combinations
from multiprocessing import Pool

from cs2 import core as C
from cs2 import store

N_CI = 20                       # replicate batches per condition (n of Table 3)
N_VALS = (5, 10, 20, 50, 100)   # replicate numbers of Figure 5
SEED = 42                       # base seed of the Monte Carlo streams

_G = None                       # decision information matrix, shared with the workers


def _init(G):
    """Give every worker process the decision information matrix."""
    global _G
    _G = np.array(G)


def _ext(combo):
    """Extended criterion, Eq. (16), of one candidate four-temperature design,
    with the TRUE response as the truth (this is what makes it an oracle)."""
    temps = [C.T_cands[i] for i in combo]
    u_true, J_star = C.true_optimum()
    crit, rinf, var = C.extended_criterion(temps, C.theta_nom, _G, C.true_traj,
                                           C.J_true, J_star, N_CI)
    return combo, crit, rinf, var


def mc_samples(th_star, Sw, n, n_mc, seed):
    """Monte Carlo regret at n replicates per condition (markers of Figure 5).

    The estimate is drawn from its asymptotic distribution N(theta*, Sw / n),
    where Sw is the sandwich covariance; for each draw the model-based
    decision is recomputed and its regret evaluated on the true process.
    Each n has its own random stream."""
    rng = np.random.default_rng([seed, n])
    L = np.linalg.cholesky(Sw / n + 1e-12 * np.eye(4))     # for correlated normal draws
    out = []
    for _ in range(n_mc):
        th = th_star + L @ rng.standard_normal(4)          # one possible estimate
        u, _ = C.find_model_opt(th, n_starts=8)            # the decision it leads to, Eq. (1)
        out.append(C.regret_true(u))                       # its regret, Eq. (2)
    return np.array(out)


def summarize_design(name, temps, Gdec_nom, n_mc, seed):
    """Everything Table 3 and Figure 5 report for one design."""
    u_true, J_star = C.true_optimum()
    # pseudo-true parameters: the model fitted to the noise-free true response
    # at the design temperatures, Eq. (12)
    th = C.pseudo_true(temps, C.true_traj, C.theta_nom,
                       rng=np.random.default_rng(seed), n_random=8)
    G, u = C.compute_Gdec(th)                      # G_dec (Eq. 6) and the recommended u*(theta*)
    I, Jm = C.sandwich_general(temps, th, C.true_traj)     # I and Omega (Eq. 13)
    Ii = np.linalg.inv(I)
    Sw = Ii @ Jm @ Ii                              # sandwich covariance I^-1 Omega I^-1 (Section 2.5)
    phi = float(np.trace(Sw @ G))                  # trace term of Eq. (15)
    rinf = C.true_optimum()[1] - C.J_true(u)       # bias floor R_inf, Eq. (14)
    ci = 1.96 * np.sqrt(np.diag(Sw) / N_CI)        # sandwich 95% confidence half-widths (Table 3)
    ci_fisher = 1.96 * np.sqrt(np.diag(Ii) / N_CI) # classical ones, for comparison
    mc = {}
    for n in N_VALS:
        s = mc_samples(th, Sw, n, n_mc, seed)
        mc[str(n)] = dict(samples=s, mean=float(s.mean()),
                          se=float(s.std(ddof=1) / np.sqrt(len(s))), median=float(np.median(s)))
    print(f"  {name:8s} {[round(T-273.15,1) for T in temps]} C  E2*={th[3]:.2f}  "
          f"T_model={u[0]-273.15:.2f} C  R_inf={rinf:.5f}  phi={phi:.4e}", flush=True)
    return dict(temps_K=temps, temps_C=[T - 273.15 for T in temps],
                above_transition=int(sum(T > C.T_trans for T in temps)),
                theta_star=th, ci95_sandwich=ci, ci95_fisher=ci_fisher,
                Sigma_sandwich=Sw, I=I, J=Jm, Gdec=G, u_model=u,
                outcomes=C.process_outcomes(u), R_inf=rinf, phi_var=phi,
                # expected regret, Eq. (15): R_inf + tr(I^-1 Omega I^-1 G_dec) / (2 n)
                asymptotic={str(n): rinf + phi / (2 * n) for n in N_VALS}, mc=mc,
                k2_fit=dict(logA2=th[2], E2=th[3]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4, help='parallel processes')
    ap.add_argument('--nmc', type=int, default=200,
                    help='Monte Carlo samples per n (manuscript: 2000)')
    a = ap.parse_args()
    t0 = time.time()
    u_true, J_star = C.true_optimum()
    print(f"true optimum: T*={u_true[0]-273.15:.2f} C, tau*={u_true[1]:.3f} min, J*={J_star:.5f}")

    # D-optimal design: exhaustive search over all 4-subsets of the 14
    # candidate temperatures, at the nominal parameters.
    dcrit = C.dopt_crit_factory(C.theta_nom)
    combos = list(combinations(range(len(C.T_cands)), 4))
    dvals = [dcrit([C.T_cands[i] for i in cb]) for cb in combos]
    xi_D = [C.T_cands[i] for i in combos[int(np.argmin(dvals))]]

    # Decision-optimal design: the same exhaustive search, but minimizing the
    # extended criterion of Eq. (16) with the true response known.
    Gdec_nom, _ = C.compute_Gdec(C.theta_nom)
    with Pool(a.workers, initializer=_init, initargs=(Gdec_nom.tolist(),)) as pool:
        ext = pool.map(_ext, combos, chunksize=20)
    ext = [e for e in ext if np.isfinite(e[1])]
    best = min(ext, key=lambda e: e[1])
    xi_dec = [C.T_cands[i] for i in best[0]]
    print(f"  designs found [{time.time()-t0:.0f}s]")

    res = {'D': summarize_design('D-opt', xi_D, Gdec_nom, a.nmc, SEED),
           'dec': summarize_design('dec-opt', xi_dec, Gdec_nom, a.nmc, SEED)}
    res['dec']['criterion'] = dict(value=best[1], R_inf_hat=best[2], var_term=best[3])

    # Curves for the figures: the Arrhenius plot of k2 (Figure 3) and the true
    # economic objective over the decision space (Figure 4).
    Tg = np.linspace(C.T_lo_exp, C.T_hi_exp, 300)
    arr = dict(T=Tg, k2_true=[C.k2_true(T) for T in Tg],
               k2_D=[np.exp(res['D']['theta_star'][2] - res['D']['theta_star'][3] / (C.R * T)) for T in Tg],
               k2_dec=[np.exp(res['dec']['theta_star'][2] - res['dec']['theta_star'][3] / (C.R * T)) for T in Tg])
    T2 = np.linspace(C.T_lo_exp, C.T_hi_exp, 81); t2 = np.linspace(C.tau_lo_dec, C.tau_hi_dec, 81)
    land = dict(T=T2, tau=t2, J=[[C.J_true([T, t]) for T in T2] for t in t2])

    store.save_json('cs2_oracle.json', dict(
        true_optimum=dict(T=u_true[0], tau=u_true[1], J=J_star,
                          outcomes=C.process_outcomes(u_true)),
        T_trans=C.T_trans, theta_nom=C.theta_nom, Gdec_nom=Gdec_nom,
        designs=res, n_vals=N_VALS, n_ci=N_CI, arrhenius=arr, landscape=land),
        nmc=a.nmc, seed=SEED, sigma=C.sigma, tau_samples=C.TAU_SAMPLES,
        T_cands=C.T_cands, n_rep_criterion=N_CI)
    print(f"done [{time.time()-t0:.0f}s]")


if __name__ == '__main__':
    main()
