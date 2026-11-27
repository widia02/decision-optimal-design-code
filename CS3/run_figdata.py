#!/usr/bin/env python3
"""
CS3: compute (not plot) the data behind Figures 9, 11, 12 and 13 of the
manuscript (Section 3.4).

    python run_figdata.py --workers 6
    python run_figdata.py --only physics,boundary        # selected parts
    python run_figdata.py --nmc 1000 --workers 6         # manuscript setting

PART       OUTPUT FILE          WHAT                                      MANUSCRIPT
physics    data/physics.json    supersaturation profiles at the           Figure 9
                                operating seed loading for three
                                cooling times; share of the nuclei
                                formed by the missing primary channel
                                against the seed loading
boundary   data/boundary.json   M_frac against cooling time on the true   Figure 11
                                process and as predicted by the models
                                fitted (noise-free) to the three fixed
                                reference designs
rate_ws    data/rate_ws.json    well-specified control (bias floor zero): Figure 12
                                the constant K of Eq. (24) by formula
                                and by direct Monte Carlo, and the
                                Monte Carlo regret at every n
rate       data/rate.json       the same under structural error for the   Figure 13
                                three fixed designs: bias floor R_inf
                                (Eq. 14), K with the sandwich covariance,
                                Monte Carlo regret, for the bound of
                                Eq. (25)
"""
import argparse, time
import numpy as np
from multiprocessing import Pool

from cs3.physics import simulate, sigma_trajectory
from cs3.decision import (tc_star, mfrac_at, CSEED_OP, MFRAC_MAX, DT,
                          optimal_multiplier, LAMBDA_M, TC_LO, TC_HI)
from cs3.measure import pseudo_true_full, fisher
from cs3.arms import fixed_designs, at_operating, LADDER_ORACLE
from cs3.regret import (sandwich, R_inf_full, leading_constant, K_formula,
                        mc_regret_samples, mc_regret_ws_samples, check_exactness)
from cs3 import store

NS_RATE = (5, 10, 20, 50, 100)        # replicate numbers n of Figure 13
NS_WS = (5, 10, 20, 50, 100, 200)     # replicate numbers n of Figure 12


# ------------------------------------------------------------------ physics
def physics():
    """Figure 9: why the missing mechanism matters for the decision."""
    traj = []
    for tc in (60.0, 180.0, 300.0):
        t, T, s = sigma_trajectory(tc, 1.0, CSEED_OP)
        r = simulate(tc, 1.0, CSEED_OP, 'true')
        traj.append(dict(tcool=tc, t=t, T=T, sigma=s, Mfrac=r['Mfrac'], Lmean=r['Lmean']))
    tcT = tc_star('true')
    Cs = [0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0]
    loading = []
    for C in Cs:
        r = simulate(tcT, 1.0, C, 'true')
        # share of the nuclei that came from the primary (missing) channel
        loading.append(dict(C=C, primary_share=r['primN'] / max(r['primN'] + r['secN'], 1e-30),
                            Mfrac=r['Mfrac'], primN=r['primN'], secN=r['secN']))
    store.save_json('physics.json', {'trajectories': traj, 'loading': loading,
                                     'tc_true': tcT, 'C_op': CSEED_OP,
                                     'mu_star': optimal_multiplier('true')})


# ------------------------------------------------------------------ boundary
def boundary():
    """Figure 11: where each fitted model places the constraint boundary."""
    tcT = tc_star('true')
    tgrid = np.linspace(TC_LO, TC_HI, 89)
    out = {'tgrid': tgrid, 'true': [mfrac_at(t, 'true') for t in tgrid],
           'tc_true': tcT, 'spec': MFRAC_MAX, 'models': {}}
    for name, d in fixed_designs(tcT).items():
        fr = pseudo_true_full(d)          # noise-free fit: pseudo-true parameters, Eq. (12)
        th = fr['x']
        tc = tc_star('model', th)         # the cooling time this model recommends
        out['models'][name] = dict(design=d, theta=th, bs=th[3], tc=tc,
                                   curve=[mfrac_at(t, 'model', th) for t in tgrid],
                                   fit={k: fr[k] for k in ('cost', 'status', 'converged')})
        print(f"  {name:22s} b_s={th[3]:.2f}  t_cool*={tc:.1f} min", flush=True)
    store.save_json('boundary.json', out)


# ------------------------------------------------------------------ rate (MC tasks)
def _task(args):
    """One Monte Carlo job (one design at one n), run in a worker process."""
    kind, design_name, n, th, Sig, nmc, seed, tcT = args
    th, Sig = np.array(th), np.array(Sig)
    t0 = time.time()
    if kind == 'ws':
        s = mc_regret_ws_samples(th, Sig, n, nmc=nmc, seed=seed)
    else:
        s = mc_regret_samples(None, n, th, Sig, nmc=nmc, tc_true=tcT, seed=seed)
    print(f"  {kind}:{design_name} n={n:3d}  mean={np.nanmean(s):.4g}  "
          f"[{time.time()-t0:.0f}s]", flush=True)
    return (design_name, n, s)


def _summ(samples):
    """Mean, standard error and median of the Monte Carlo regrets."""
    s = np.asarray(samples, float); s = s[~np.isnan(s)]
    return dict(mean=float(s.mean()), se=float(s.std(ddof=1) / np.sqrt(len(s))),
                median=float(np.median(s)), n_ok=int(len(s)))


def rate_ws(workers, nmc, nsamp, seed):
    """Figure 12: the 1/sqrt(n) rate of Eq. (24) in a well-specified control.

    The data-generating process is here the reduced model itself (at the
    parameters fitted to the oracle design), so there is no structural error
    and no bias floor; the constraint and the kink of the loss remain."""
    tcT = tc_star('true')
    d = at_operating(DT / tcT, LADDER_ORACLE)
    fr = pseudo_true_full(d)
    th = fr['x']
    Sig = np.linalg.inv(fisher(d, th))          # well specified: Sigma = I^-1
    K, Kse = leading_constant(th, Sig, nsamp=nsamp, seed=seed)
    Kf, c = K_formula(th, Sig)
    print(f"  ws: K_direct={K:.4g} +- {Kse:.2g}   K_formula={Kf:.4g}", flush=True)
    tasks = [('ws', 'ws', n, th.tolist(), Sig.tolist(), nmc, seed + 1, tcT) for n in NS_WS]
    with Pool(workers) as pool:
        res = pool.map(_task, tasks)
    mc = {str(n): dict(samples=s, **_summ(s)) for _, n, s in res}
    store.save_json('rate_ws.json', dict(design=d, theta_ws=th, Sigma=Sig, ns=NS_WS,
                                         K_direct=K, K_direct_se=Kse, K_formula=Kf,
                                         c=c, mc=mc, exact=check_exactness(th)),
                    nmc=nmc, nsamp=nsamp, seed=seed)


def rate(workers, nmc, nsamp, seed):
    """Figure 13: regret against n under structural error, for the three fixed
    designs: bias floor R_inf (Eq. 14) plus K / sqrt(n) with the sandwich
    covariance, the upper bound of Eq. (25)."""
    tcT = tc_star('true')
    designs = fixed_designs(tcT)
    info, tasks = {}, []
    for name, d in designs.items():
        ri = R_inf_full(d, tc_true=tcT)       # bias floor and pseudo-true parameters
        th = ri['theta_star']
        Sig = sandwich(d, th)                 # sandwich covariance I^-1 Omega I^-1
        K, Kse = leading_constant(th, Sig, nsamp=nsamp, seed=seed)
        Kf, c = K_formula(th, Sig)
        info[name] = dict(design=d, R_inf=ri['R_inf'], theta_star=th, tc_star=ri['tc_star'],
                          fit=ri['fit'], Sigma=Sig, K_direct=K, K_direct_se=Kse,
                          K_formula=Kf, c=c, exact=check_exactness(th))
        print(f"  {name:22s} R_inf={ri['R_inf']:.3f}  K_direct={K:.4g}+-{Kse:.2g}  "
              f"K_formula={Kf:.4g}", flush=True)
        tasks += [('mis', name, n, th.tolist(), Sig.tolist(), nmc, seed + 1, tcT)
                  for n in NS_RATE]
    with Pool(workers) as pool:
        res = pool.map(_task, tasks)
    for name, n, s in res:
        info[name].setdefault('mc', {})[str(n)] = dict(samples=s, **_summ(s))
    store.save_json('rate.json', dict(ns=NS_RATE, designs=info),
                    nmc=nmc, nsamp=nsamp, seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='physics,boundary,rate_ws,rate', help='parts to run')
    ap.add_argument('--workers', type=int, default=4, help='parallel processes')
    ap.add_argument('--nmc', type=int, default=200, help='Monte Carlo samples per n (manuscript: 1000)')
    ap.add_argument('--nsamp', type=int, default=1000, help='samples for K_direct')
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    parts = [p.strip() for p in a.only.split(',') if p.strip()]
    for p in parts:
        print(f"\n== {p}", flush=True)
        t0 = time.time()
        if p == 'physics':
            physics()
        elif p == 'boundary':
            boundary()
        elif p == 'rate_ws':
            rate_ws(a.workers, a.nmc, a.nsamp, a.seed)
        elif p == 'rate':
            rate(a.workers, a.nmc, a.nsamp, a.seed)
        else:
            raise SystemExit(f'unknown part: {p}')
        print(f"   [{time.time()-t0:.0f}s]", flush=True)


if __name__ == '__main__':
    main()
