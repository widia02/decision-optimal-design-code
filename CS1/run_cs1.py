#!/usr/bin/env python3
"""
CS1: compute everything of the first case study (manuscript Section 3.2).

    python run_cs1.py

Runs in well under a minute.  The steps follow Algorithm 1 of the manuscript:

  1. true optimum of the decision problem (Eq. 27)
  2. decision information matrix G_dec = B^T H^-1 B (Eqs. 3, 4, 6), and the
     self-checks of all closed-form expressions
  3. exhaustive search for the D-optimal and the decision-optimal four-point
     designs (Eq. 8)
  4. the two criteria of both designs and the expected regret (Eq. 7)
  5. one simulated data set with n = 20 replicates per condition, fitted by
     maximum likelihood, with 95% confidence intervals (Table 2)
  6. Monte Carlo check of the expected regret for n = 2 ... 500 (Figure 2)
  7. the yield and sensitivity maps over the experimental space (Figure 1)

OUTPUT   data/cs1.json   ->   Tables 1 and 2, Figures 1 and 2

RANDOM NUMBERS.  Independent, reproducible streams:
  default_rng([seed_table, design])     the data set of Table 2
  default_rng([seed_mc, n, design])     the Monte Carlo samples at each n
with design = 0 for the D-optimal and 1 for the decision-optimal design.
"""
import argparse, time
import numpy as np

from cs1 import core as C
from cs1 import store

N_TABLE = 20                                   # replicates per condition in Table 2
N_VALS = (2, 5, 10, 20, 50, 100, 200, 500)     # replicate numbers of Figure 2
SEED_TABLE, SEED_MC = 42, 2026


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmc', type=int, default=1_000_000,
                    help='Monte Carlo samples per design and n (manuscript: 1e6)')
    ap.add_argument('--n-table', type=int, default=N_TABLE,
                    help='replicates per condition of the simulated data set')
    ap.add_argument('--seed-table', type=int, default=SEED_TABLE)
    ap.add_argument('--seed-mc', type=int, default=SEED_MC)
    a = ap.parse_args()
    t0 = time.time()

    # ---- 1. true optimum (Algorithm 1, step 2)
    tau_star, J_star = C.true_optimum()
    print(f"true optimum: tau* = {tau_star:.4f} min, J* = {J_star:.5f}")

    # ---- 2. decision information matrix (steps 3-5) and self-checks
    di = C.decision_information(C.theta_true)
    H, B, G = di['H'], di['B'], di['G']
    assert H > 0, "the optimum is not a strict interior maximum"
    assert C.tau_lo_dec < tau_star < C.tau_hi_dec, "the optimum is not interior"
    print(f"H = {H:.5f}   B = {np.round(B, 5)}   diag(G_dec) = {np.round(np.diag(G), 5)}")
    checks = C.self_checks()
    for k, v in checks.items():
        print(f"  check {k:30s} relative difference {v:.1e}")

    # ---- 3. exhaustive design search (step 6)
    xi_D, xi_dec, n_adm = C.design_search(C.theta_true, G)
    designs = {'D': xi_D, 'dec': xi_dec}
    print(f"designs found among {n_adm} admissible subsets [{time.time()-t0:.0f}s]")

    # ---- 4. criteria, 5. Table 2, 6. Monte Carlo
    res = {}
    for k, (name, xi) in enumerate(designs.items()):
        I = C.fisher(xi, C.theta_true)                       # Fisher information at the true parameters
        phi = C.phi_dec(I, G)                                # decision criterion, Eq. (8)
        # one simulated data set and its fit (step 7)
        data = C.simulate_means(xi, a.n_table, np.random.default_rng([a.seed_table, k]))
        f = C.fit(xi, data, a.n_table)
        ci = C.conf_halfwidth(xi, f['theta'], a.n_table)
        tau_hat = float(C.tau_opt(f['theta']))               # the decision this fit leads to
        # Monte Carlo check of Eq. (7)
        mc = {}
        for n in N_VALS:
            m, se, clip = C.mc_regret(I, n, a.nmc, np.random.default_rng([a.seed_mc, n, k]))
            asy = C.expected_regret(I, G, n)
            mc[str(n)] = dict(mean=m, se=se, asymptotic=asy, rel_dev=m / asy - 1.0,
                              share_at_bound=clip)
        res[name] = dict(
            points_K=xi, points_C=[(T - 273.15, t) for T, t in xi],
            fisher=I, log_det=C.log_det(I), det=float(np.linalg.det(I)), phi_dec=phi,
            expected_regret_n_table=C.expected_regret(I, G, a.n_table),
            table=dict(n=a.n_table, data=data, theta_hat=f['theta'], ci95=ci,
                       ci95_at_truth=C.conf_halfwidth(xi, C.theta_true, a.n_table),
                       tau_hat=tau_hat, regret=float(C.regret(tau_hat)),
                       fit={q: f[q] for q in ('cost', 'status', 'optimality', 'converged',
                                              'theta_spread', 'n_starts')}),
            mc=mc)
        print(f"  {name:4s} {[(round(T-273.15,1), round(t,2)) for T,t in xi]}  log det I = "
              f"{C.log_det(I):.2f}  Phi_dec = {phi:.3e}  fit converged: {f['converged']} "
              f"(spread {f['theta_spread']:.1e})")
    ratio = res['D']['phi_dec'] / res['dec']['phi_dec']
    worst = max(abs(v['rel_dev']) for d in res.values() for v in d['mc'].values())
    worst_se = max(v['se'] / v['mean'] for d in res.values() for v in d['mc'].values())
    print(f"Phi_dec ratio D-optimal / decision-optimal = {ratio:.3f}")
    print(f"Monte Carlo vs Eq. (7): largest deviation {100*worst:.2f}% "
          f"(largest relative standard error {100*worst_se:.2f}%)")

    # ---- 7. maps over the experimental space (Figure 1 and the sensitivity map)
    Tg = np.linspace(C.T_lo_exp, C.T_hi_exp, 81)
    tg = np.linspace(C.tau_lo_exp, C.tau_hi_exp, 79)
    TT, tt = np.meshgrid(Tg, tg)
    yield_b = C.conc(tt, TT, C.theta_true)[1]
    sens_norm = np.linalg.norm(C.sensitivities(TT, tt, C.theta_true)[1], axis=-1)
    # ridge of maximum yield at each temperature: Eq. (27) with the rate constants at T
    k1, k2 = C.rate_constants(Tg, C.theta_true)
    ridge = np.log(k2 / k1) / (k2 - k1)

    store.save_json('cs1.json', dict(
        theta_true=C.theta_true, T_op=C.T_op,
        true_optimum=dict(tau=tau_star, J=J_star),
        H=H, B=B, Gdec=G, Gdec_diag=np.diag(G), checks=checks,
        n_admissible=n_adm, designs=res, phi_dec_ratio=ratio,
        mc_worst_rel_dev=worst, n_vals=N_VALS,
        maps=dict(T=Tg, tau=tg, yield_b=yield_b, sens_norm=sens_norm, ridge=ridge)),
        nmc=a.nmc, n_table=a.n_table, seed_table=a.seed_table, seed_mc=a.seed_mc,
        sigma=C.sigma, n_grid=C.N_GRID, n_points=C.N_POINTS,
        seed_scheme='default_rng([seed_table, design]); default_rng([seed_mc, n, design]); '
                    'design 0 = D-optimal, 1 = decision-optimal')
    print(f"done [{time.time()-t0:.0f}s]")


if __name__ == '__main__':
    main()
