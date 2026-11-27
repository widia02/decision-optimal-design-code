#!/usr/bin/env python3
"""
CS3: budget-matched comparison of the four complete workflows (manuscript
Section 3.4, "Budget-matched sequential evaluation"; protocol in Section 3.1).

    python run_mc.py --nmc 100 --workers 6
    python run_mc.py --nmc 500 --workers 6        # manuscript setting

Each repetition runs all four arms of cs3/arms.py on their own noisy
experiments: design -> experiments -> fit -> (re-design -> experiments ->
refit) -> recommended cooling time.  The recommendation is then applied to the
TRUE process, where its regret (Eq. 21, in minutes), the true nucleated mass
fraction and whether the specification is met are recorded.

RANDOM NUMBERS.  Each arm of each repetition has its own reproducible stream,
default_rng([2000 + repetition, arm index]).  A repetition therefore gives the
same data no matter how many repetitions are run, and a run can be continued
later with --start without repeating anything:

    python run_mc.py --start 500 --nmc 500 --out mc_results_2
    python tables.py --src mc_results mc_results_2      # pools both files

OUTPUT
  data/mc_results.json   full record of every repetition (rewritten after each
                         one, so an interrupted run keeps what it has)
  data/mc_results.csv    one row per repetition and arm
  -> Table 4 (lower part), Figure 14
"""
import argparse, time
import numpy as np
from multiprocessing import Pool

from cs3.physics import THETA_NOM
from cs3.measure import NREP, FIT_DIFF_STEP, FIT_NSTARTS, FIT_MAX_NFEV
from cs3.arms import (ARMS, SCREEN, CANDIDATES, LADDER_C1, LADDER_C2,
                      LADDER_ORACLE, fim_table)
from cs3.decision import (tc_star, evaluate_on_true, regret, batch_time,
                          LAMBDA_M, MFRAC_MAX, CSEED_OP)
from cs3 import store

_FIM = None      # Fisher information of the candidates at the nominal parameters
_TCT = None      # true optimal cooling time (needed to compute the regret)


def _init():
    """Computed once per worker process: quantities shared by all repetitions."""
    global _FIM, _TCT
    _FIM = fim_table(THETA_NOM)
    _TCT = tc_star('true')


def one(mc):
    """One repetition: run the four arms and score each recommendation on the
    true process.  A failure of one arm is recorded, not raised, so that it
    cannot stop a long run."""
    if _FIM is None:
        _init()
    out = {}
    for ai, (name, fn) in enumerate(ARMS.items()):
        rng = np.random.default_rng([2000 + mc, ai])
        t0 = time.time()
        try:
            if name == 'd_oracle':
                th, tc, d, info = fn(rng, fim_nom=_FIM, tc_true=_TCT)
            else:
                th, tc, d, info = fn(rng, fim_nom=_FIM)
            rec = dict(mc=mc, arm=name, design=d, theta=th, tc=tc, info=info)
            if tc == tc:                              # a recommendation exists (not NaN)
                ev = evaluate_on_true(tc)             # apply it to the true process
                rec.update(regret=regret(tc, tc_true=_TCT), Mfrac=ev['Mfrac'],
                           Lmean=ev['Lmean'], batch=ev['ttotal'],
                           feasible=ev['feasible'], err=abs(tc - _TCT))
            else:
                rec.update(regret=None, Mfrac=None, Lmean=None, batch=None,
                           feasible=None, err=None)
        except Exception as e:
            rec = dict(mc=mc, arm=name, error=repr(e))
        rec['seconds'] = time.time() - t0
        out[name] = rec
    return mc, out


def csv_rows(res):
    """Flatten the records into one table row per repetition and arm."""
    rows = []
    for name, recs in res.items():
        for r in recs:
            info = r.get('info') or {}
            fit = info.get('fit') or {}
            th = r.get('theta')
            th = [None] * 4 if th is None else list(th)
            rows.append(dict(
                mc=r.get('mc'), arm=name, tc=r.get('tc'), regret=r.get('regret'),
                Mfrac=r.get('Mfrac'), Lmean=r.get('Lmean'), batch=r.get('batch'),
                feasible=r.get('feasible'), err=r.get('err'),
                theta_logkg=th[0], theta_g=th[1], theta_logks=th[2], theta_bs=th[3],
                fit_cost=fit.get('cost'), fit_status=fit.get('status'),
                fit_nfev=fit.get('nfev'), fit_converged=fit.get('converged'),
                design=';'.join(f'{c}@{r_:.4f}' for c, r_ in (r.get('design') or [])),
                error=r.get('error')))
    return rows


FIELDS = ['mc', 'arm', 'tc', 'regret', 'Mfrac', 'Lmean', 'batch', 'feasible', 'err',
          'theta_logkg', 'theta_g', 'theta_logks', 'theta_bs', 'fit_cost',
          'fit_status', 'fit_nfev', 'fit_converged', 'design', 'error']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmc', type=int, default=100,
                    help='number of repetitions (manuscript: 500)')
    ap.add_argument('--workers', type=int, default=4, help='parallel processes')
    ap.add_argument('--start', type=int, default=0, help='first repetition index')
    ap.add_argument('--out', default='mc_results', help='data/<out>.json/.csv')
    a = ap.parse_args()

    tcT = tc_star('true')
    print(f"TRUE optimum: t_cool={tcT:.2f} min, batch={batch_time(tcT):.1f} min "
          f"(C_seed={CSEED_OP} g/L)", flush=True)
    print(f"Running {a.nmc} repetitions on {a.workers} workers...", flush=True)
    settings = dict(nmc=a.nmc, start=a.start, workers=a.workers, NREP=NREP,
                    seed_scheme='default_rng([2000+mc, arm_index])',
                    fit=dict(diff_step=FIT_DIFF_STEP, nstarts=FIT_NSTARTS,
                             max_nfev=FIT_MAX_NFEV),
                    LAMBDA_M=LAMBDA_M, MFRAC_MAX=MFRAC_MAX, SCREEN=SCREEN,
                    CANDIDATES=CANDIDATES, LADDER_C1=LADDER_C1,
                    LADDER_C2=LADDER_C2, LADDER_ORACLE=LADDER_ORACLE)
    res = {k: [] for k in ARMS}
    t0 = time.time()
    reps = range(a.start, a.start + a.nmc)
    with Pool(a.workers, initializer=_init) as pool:
        for mc, out in pool.imap_unordered(one, reps):
            for k in ARMS:
                res[k].append(out[k])
            done = len(res['a_oneshot_dopt'])
            msg = '  '.join(f"{k[0]}={store.nan(out[k].get('regret')):.2f}" for k in ARMS)
            print(f"  mc={mc:3d} ({done}/{a.nmc}) [{time.time()-t0:.0f}s]  {msg}", flush=True)
            store.save_json(f'{a.out}.json',
                            {'tc_true': tcT, 'batch_true': batch_time(tcT), 'res': res},
                            **settings)
    for k in res:
        res[k].sort(key=lambda r: r.get('mc', 0))
    store.save_json(f'{a.out}.json',
                    {'tc_true': tcT, 'batch_true': batch_time(tcT), 'res': res}, **settings)
    store.save_csv(f'{a.out}.csv', csv_rows(res), FIELDS)
    print(f"\nfinished in {time.time()-t0:.0f}s", flush=True)


if __name__ == '__main__':
    main()
