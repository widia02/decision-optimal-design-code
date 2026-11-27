#!/usr/bin/env python3
"""
CS2, part 2: budget-matched comparison of four complete workflows (manuscript
Section 3.3, "Budget-matched sequential evaluation"; protocol in Section 3.1).

    python run_sequential.py --nmc 100 --workers 6
    python run_sequential.py --nmc 1000 --workers 6       # manuscript setting
    python run_sequential.py --sweep 2,3,4,5 --nmc 30     # vary the screening share n0

PURPOSE.  In part 1 the designer knew the true response.  Here nobody does:
each workflow has to get its information from its own noisy experiments.  Every
workflow ("arm") gets the same budget of N conditions with N_REP replicate
batches each, and the whole chain

    design -> simulate experiments -> fit -> (re-design -> experiments -> refit) -> decide

is repeated over many noise realizations.  The regret of each final decision is
evaluated on the true process.

THE FOUR ARMS (Section 3.1)
  (a) one-shot D-optimal        all N conditions designed at once at the
                                nominal parameters
  (b) sequential D-optimal      n0 D-optimal screening conditions, refit, the
                                remaining N - n0 conditions D-optimal at the
                                refitted parameters; all data fitted at face
                                value (the classical adaptive workflow)
  (c) sequential decision-      Algorithm 2: the SAME screening data as (b),
      oriented                  diagnosis, N - n0 conditions by the extended
                                criterion (Eq. 16) with the plug-in truth,
                                final fit without the flagged screening
                                conditions
  (d) oracle                    fixed design from the extended criterion with
                                the true response known; a reference, not a
                                workflow anyone could run

Arms (b) and (c) share the screening data, the adaptivity and the search
routine.  They differ only in how the second-stage conditions are chosen, so
the difference between them is the effect of the criterion.

RANDOM NUMBERS.  Every data set has its own reproducible stream,
default_rng([seed, repetition, k]): k = 0 is the screening data shared by (b)
and (c), k = 1..4 are the arms' own experiments.  A repetition therefore gives
the same data no matter how many repetitions are run or in which order.

OUTPUT
  data/<out>.json   full record of every repetition (rewritten as repetitions
                    finish, so an interrupted run keeps what it has)
  data/<out>.csv    one row per repetition and arm
  -> Table 4 (upper part), Figures 6, 7 and 8
"""
import argparse, time
import numpy as np
from multiprocessing import Pool

from cs2 import core as C
from cs2 import store

# Defaults = manuscript settings: N = 8 conditions, n0 = 3 for screening,
# 50 replicate batches per condition.
N_TOTAL, N0, N_REP, SEED = 8, 3, 50, 1234
_FIX = None                     # data-independent designs, shared with the workers


def fixed_state(n0, n_total, n_rep):
    """Designs that do not depend on any data: the screening design, the
    one-shot D-optimal design of arm (a) and the oracle design of arm (d).
    Also returns their bias floors R_inf (Eq. 14)."""
    u_true, J_star = C.true_optimum()
    dcrit = C.dopt_crit_factory(C.theta_nom)              # D-optimality at the nominal parameters
    seed2 = C.best_seed_pair(dcrit)                       # best pair of temperatures to start from
    xi_screen = C.greedy_design(seed2, n0 - 2, dcrit)     # screening: n0 D-optimal conditions
    xi_a = C.greedy_design(seed2, n_total - 2, dcrit)     # arm (a): all N conditions D-optimal
    G_nom, _ = C.compute_Gdec(C.theta_nom)
    # arm (d): extended criterion, Eq. (16), evaluated with the TRUE response
    ocrit = lambda temps: C.extended_criterion(temps, C.theta_nom, G_nom, C.true_traj,
                                               C.J_true, J_star, n_rep)[0]
    xi_d = C.greedy_design(C.best_seed_pair(ocrit) or seed2, n_total - 2, ocrit)
    floors = {}
    for k, xi in (('a', xi_a), ('d', xi_d)):
        r, th, u = C.R_inf_of(xi, C.true_traj, C.J_true, J_star, C.theta_nom)
        floors[k] = dict(R_inf=r, theta_star=th, u=u)
    return dict(xi_screen=xi_screen, xi_a=xi_a, xi_d=xi_d, G_nom=G_nom, floors=floors)


def _init(fix):
    """Give every worker process the data-independent designs."""
    global _FIX
    _FIX = fix


def _arm_out(theta, temps, new=None, extra=None):
    """The result record of one arm: from the fitted parameters `theta`, compute
    the model-based decision (Eq. 1), apply it to the TRUE process and store
    its regret (Eq. 2).  `temps` is the design used, `new` its second-stage
    part (arms b and c)."""
    u, _ = C.find_model_opt(theta)
    o = dict(theta=theta, E2=float(theta[3]), u=[float(u[0]), float(u[1])],
             T_C=float(u[0] - 273.15), tau=float(u[1]), J_true=C.J_true(u),
             regret=C.regret_true(u), design_C=[float(T - 273.15) for T in temps])
    if new is not None:
        o['new_C'] = [float(T - 273.15) for T in new]
        o['new_above_Ttr'] = int(sum(T > C.T_trans for T in new))   # "Above T_tr" of Table 4
    if extra:
        o.update(extra)
    return o


def run_one_rep(args):
    """One repetition (one noise realization) of all four arms."""
    rep, n0, n_total, n_rep, ttr_rule, seed = args
    F = _FIX
    xi_s, xi_a, xi_d, G_nom = F['xi_screen'], F['xi_a'], F['xi_d'], np.array(F['G_nom'])
    st = lambda k: np.random.default_rng([seed, rep, k])   # random stream number k of this repetition
    t0 = time.time()
    out = {'rep': rep}

    # ---- Algorithm 2, step 1 (screening): run the D-optimal screening design.
    #      These data are shared by arms (b) and (c).
    data_screen = C.simulate_data(xi_s, st(0), n_rep)
    # ---- Algorithm 2, step 2 (diagnosis): fit, lack-of-fit test, interval of
    #      the transition temperature, plug-in truth.
    diag = C.diagnose(data_screen, n_rep, ttr_rule)
    th_s = diag['theta_hat']                               # the model fitted to the screening data
    out['screen'] = dict(data=data_screen, theta_smooth=th_s, ssr_smooth=diag['ssr_smooth'],
                         detected=diag['detected'], stat=diag['stat'],
                         T_plug_C=None if diag['T_plug'] is None else diag['T_plug'] - 273.15,
                         T_min_C=diag['T_min'] - 273.15,
                         interval_C=[x - 273.15 for x in diag['interval']],
                         contiguous=diag['contiguous'], theta_pw=diag['theta_pw'],
                         profile_ssr=diag['profile_ssr'],
                         profile_grid_C=diag['profile_grid'] - 273.15)

    # ---- Arm (a): one-shot D-optimal.  Run the fixed design, fit, decide.
    th_a, _ = C.fit_smooth(C.simulate_data(xi_a, st(1), n_rep))
    out['a'] = _arm_out(th_a, xi_a)

    # ---- Arm (b): sequential D-optimal.  The second stage maximizes the
    #      information at the parameters fitted to the screening data, and the
    #      final fit uses ALL data at face value.
    dcrit_hat = C.dopt_crit_factory(th_s)
    xi_b_new = C.greedy_design(xi_s, n_total - n0, dcrit_hat)[len(xi_s):]
    th_b, _ = C.fit_smooth(data_screen + C.simulate_data(xi_b_new, st(2), n_rep))
    out['b'] = _arm_out(th_b, list(xi_s) + xi_b_new, new=xi_b_new)

    # ---- Arm (c): sequential decision-oriented (Algorithm 2, steps 3 and 4).
    # Decision information matrix at the screening fit (Eq. 6).  If the fitted
    # model has no strict interior optimum, the nominal one is used instead.
    Gd, _ = C.compute_Gdec(th_s)
    if Gd is None:
        Gd = G_nom
    # The plug-in truth from the diagnosis stands in for the unknown truth:
    # its objective and its optimum.
    Jt = diag['Jtruth']
    _, J_truth_star = C.argmax_generic(Jt, n_starts=8)
    # Data-reuse rule: screening conditions above the plug-in transition are
    # flagged; only the others are kept.
    flagged = C.flag_high_mismatch(xi_s, diag)
    kept0 = [T for T in xi_s if T not in flagged]
    # Step 3: add the N - n0 second-stage conditions one at a time, each time
    # the candidate temperature that minimizes the extended criterion,
    # Eq. (16), with the plug-in bias term R_inf_hat and the plug-in Omega_hat.
    steps, xi_c_new = [], []
    dfall = C.dopt_crit_factory(th_s)
    for _ in range(n_total - n0):
        best = (np.inf, None, np.nan, np.nan)
        for T in C.T_cands:
            c, rinf, var = C.extended_criterion(kept0 + xi_c_new + [T], th_s, Gd,
                                                diag['truth_fn'], Jt, J_truth_star, n_rep)
            if c < best[0]:
                best = (c, T, rinf, var)
        if best[1] is None:
            # No candidate gives an identifiable design yet (possible while
            # fewer than two distinct temperatures are kept): fall back to the
            # D-optimal pick for this one step.
            T = min(C.T_cands, key=lambda T: dfall(kept0 + xi_c_new + [T]))
            best = (np.nan, T, np.nan, np.nan)
        xi_c_new.append(best[1])
        steps.append(dict(T_C=float(best[1] - 273.15), crit=best[0], R_inf_hat=best[2],
                          var_term=best[3]))
    # Step 4 (refit and decide): fit the kept screening data together with the
    # new data.  The flagged screening conditions are excluded.
    kept_data = [d for d in data_screen if d['T'] not in flagged]
    rng_c = st(3)
    data_c = kept_data + C.simulate_data(xi_c_new, rng_c, n_rep)
    guard = False
    if len({round(d['T'], 6) for d in data_c}) < 2:
        # Safeguard: the Arrhenius parameters need at least two distinct
        # temperatures.  If the kept data had fewer, the full screening data
        # would be used after all.  (Recorded in `guard_used`.)
        guard = True
        data_c = data_screen + C.simulate_data(xi_c_new, rng_c, n_rep)
    th_c, _ = C.fit_smooth(data_c)
    out['c'] = _arm_out(th_c, kept0 + xi_c_new, new=xi_c_new, extra=dict(
        flagged_C=[float(T - 273.15) for T in flagged], n_flag=len(flagged),
        guard_used=guard, greedy_steps=steps, J_truth_star=J_truth_star))

    # ---- Arm (d): oracle.  The true response entered its DESIGN only; here it
    #      runs a noisy campaign and fits the misspecified model like the
    #      other arms, so its regret is not zero.
    th_d, _ = C.fit_smooth(C.simulate_data(xi_d, st(4), n_rep))
    out['d'] = _arm_out(th_d, xi_d)
    out['seconds'] = time.time() - t0
    return out


CSV_FIELDS = ['rep', 'arm', 'regret', 'T_C', 'tau', 'J_true', 'E2', 'new_above_Ttr',
              'n_flag', 'detected', 'T_plug_C', 'T_min_C', 'interval_lo_C', 'interval_hi_C',
              'design_C', 'new_C']


def csv_rows(reps):
    """Flatten the repetition records into one table row per repetition and arm."""
    rows = []
    for r in reps:
        sc = r['screen']
        for k in 'abcd':
            o = r[k]
            rows.append(dict(rep=r['rep'], arm=k, regret=o['regret'], T_C=o['T_C'],
                             tau=o['tau'], J_true=o['J_true'], E2=o['E2'],
                             new_above_Ttr=o.get('new_above_Ttr'), n_flag=o.get('n_flag'),
                             detected=sc['detected'], T_plug_C=sc['T_plug_C'],
                             T_min_C=sc['T_min_C'], interval_lo_C=sc['interval_C'][0],
                             interval_hi_C=sc['interval_C'][1],
                             design_C=';'.join(f'{x:.2f}' for x in o['design_C']),
                             new_C=';'.join(f'{x:.2f}' for x in o.get('new_C', []))))
    return rows


def run_study(n0, n_total, n_rep, nmc, workers, ttr_rule, seed, out_name, start=0):
    """Run `nmc` repetitions (indices start .. start + nmc - 1) in parallel and
    store them."""
    t0 = time.time()
    fix = fixed_state(n0, n_total, n_rep)
    print(f"  screening {[round(T-273.15,1) for T in fix['xi_screen']]} C | "
          f"(a) {sorted(round(T-273.15,1) for T in fix['xi_a'])} | "
          f"(d) {sorted(round(T-273.15,1) for T in fix['xi_d'])}  "
          f"R_inf floors a={fix['floors']['a']['R_inf']:.5f} d={fix['floors']['d']['R_inf']:.5f} "
          f"[{time.time()-t0:.0f}s]", flush=True)
    settings = dict(n0=n0, n_total=n_total, n_rep=n_rep, nmc=nmc, start=start,
                    ttr_rule=ttr_rule, seed=seed, sigma=C.sigma,
                    seed_scheme='default_rng([seed, rep, k]); k=0 screening, 1..4 arms a..d')
    payload = lambda reps: dict(
        fixed=dict(xi_screen_C=[T - 273.15 for T in fix['xi_screen']],
                   xi_a_C=[T - 273.15 for T in fix['xi_a']],
                   xi_d_C=[T - 273.15 for T in fix['xi_d']], floors=fix['floors']),
        true_optimum=dict(zip(('T', 'tau'), C.true_optimum()[0]), J=C.true_optimum()[1]),
        T_trans_C=C.T_trans - 273.15, reps=reps)
    reps = []
    args = [(r, n0, n_total, n_rep, ttr_rule, seed) for r in range(start, start + nmc)]
    with Pool(workers, initializer=_init, initargs=(fix,)) as pool:
        for o in pool.imap_unordered(run_one_rep, args):
            reps.append(o)
            print(f"    rep {o['rep']:3d} ({len(reps)}/{nmc}) a={o['a']['regret']:.2e} "
                  f"b={o['b']['regret']:.2e} c={o['c']['regret']:.2e} d={o['d']['regret']:.2e} "
                  f"T_plug={store.nan(o['screen']['T_plug_C']):.1f} "
                  f"int=[{o['screen']['interval_C'][0]:.1f},{o['screen']['interval_C'][1]:.1f}] "
                  f"[{o['seconds']:.0f}s]", flush=True)
            if len(reps) % 5 == 0:                 # save progress every five repetitions
                store.save_json(f'{out_name}.json', payload(reps), **settings)
    reps.sort(key=lambda o: o['rep'])
    store.save_json(f'{out_name}.json', payload(reps), **settings)
    store.save_csv(f'{out_name}.csv', csv_rows(reps), CSV_FIELDS)
    print(f"  done [{time.time()-t0:.0f}s]", flush=True)
    return reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmc', type=int, default=100,
                    help='number of repetitions (manuscript: 1000)')
    ap.add_argument('--n0', type=int, default=N0, help='screening conditions')
    ap.add_argument('--n-total', type=int, default=N_TOTAL, help='total budget N of conditions')
    ap.add_argument('--n-rep', type=int, default=N_REP, help='replicate batches per condition')
    ap.add_argument('--workers', type=int, default=4, help='parallel processes')
    ap.add_argument('--ttr-rule', default='lower', choices=['lower', 'point'],
                    help="plug-in transition: 'lower' end of the profile-likelihood "
                         "interval (Algorithm 2) or the profile minimizer ('point')")
    ap.add_argument('--seed', type=int, default=SEED)
    ap.add_argument('--out', default='cs2_seq', help='name of the output files in data/')
    ap.add_argument('--start', type=int, default=0, help='index of the first repetition')
    ap.add_argument('--sweep', default='', help='comma-separated n0 values, e.g. 2,3,4,5')
    a = ap.parse_args()
    if a.sweep:
        for n0 in [int(x) for x in a.sweep.split(',')]:
            print(f"\n== n0 = {n0}", flush=True)
            run_study(n0, a.n_total, a.n_rep, a.nmc, a.workers, a.ttr_rule, a.seed,
                      f'{a.out}_n0_{n0}', a.start)
    else:
        assert 2 <= a.n0 <= a.n_total - 1
        run_study(a.n0, a.n_total, a.n_rep, a.nmc, a.workers, a.ttr_rule, a.seed,
                  a.out, a.start)


if __name__ == '__main__':
    main()
