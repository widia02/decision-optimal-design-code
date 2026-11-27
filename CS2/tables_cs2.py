#!/usr/bin/env python3
"""
CS2 tables and summary statistics, made ONLY from the files in data/ (nothing
is simulated here, so this script runs in seconds and can be repeated freely).

    python tables_cs2.py                    # uses data/cs2_oracle.json and data/cs2_seq.json
    python tables_cs2.py --seq cs2_seq_n0_4 # another sequential run, e.g. from --sweep

INPUT  -> OUTPUT                                        -> MANUSCRIPT
  data/cs2_oracle.json -> tables/cs2_oracle_rows.tex    -> Table 3
  data/<seq>.json      -> tables/<seq>_rows.tex         -> Table 4, upper part
                          data/<seq>_summary.json       -> the numbers quoted in
                                                           the text of Section 3.3

The summary also prints the statistics behind the discussion of the
conservative plug-in rule: detection rate, the profile-likelihood interval of
the transition temperature, how often a second-stage condition landed above
the transition, and how many screening conditions were flagged.

Because the regret distributions are skewed, the median is the main summary;
its 95% confidence interval is obtained by the bootstrap (Section 3.1).
"""
import argparse, os
import numpy as np
from cs2 import store

ARMS = {'a': '(a) one-shot D-optimal', 'b': '(b) sequential D-optimal',
        'c': '(c) sequential decision-oriented', 'd': '(d) oracle'}


def boot_ci(x, stat=np.median, nboot=2000, seed=0):
    """Bootstrap 95% confidence interval of a statistic (default: the median).

    The bootstrap asks: how much would the statistic change if the Monte Carlo
    study were repeated?  It imitates the repetition by resampling the observed
    values with replacement `nboot` times and takes the central 95% of the
    resulting statistics.  No distributional assumption is needed, which suits
    the skewed regret distributions."""
    rng = np.random.default_rng(seed)
    b = [stat(rng.choice(x, len(x), replace=True)) for _ in range(nboot)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def oracle_tables():
    """Print and write the rows of Table 3 (designs with the true response known)."""
    d = store.load_json('cs2_oracle.json')
    D, X, T = d['designs']['D'], d['designs']['dec'], d['true_optimum']
    names = ['log A1', 'E1', 'log A2', 'E2']
    print("\n== four-temperature designs (true response known)")
    print(f"  D-opt  : {[round(x,1) for x in D['temps_C']]} C ({D['above_transition']}/4 above)")
    print(f"  dec-opt: {[round(x,1) for x in X['temps_C']]} C ({X['above_transition']}/4 above)")
    print(f"{'':10s}{'nominal':>10s}{'D-opt':>22s}{'dec-opt':>22s}")
    for i, nm in enumerate(names):
        print(f"{nm:10s}{d['theta_nom'][i]:10.3f}{D['theta_star'][i]:12.3f} +- {D['ci95_sandwich'][i]:6.3f}"
              f"{X['theta_star'][i]:12.3f} +- {X['ci95_sandwich'][i]:6.3f}")
    keys = [('T_C', 'T* (C)', '.2f'), ('tau', 'tau* (min)', '.3f'), ('b', 'yield b', '.4f'),
            ('XA', 'conversion', '.4f'), ('SB', 'selectivity', '.4f'),
            ('cost_T', 'heating cost', '.4f'), ('cost_tau', 'time cost', '.4f'), ('J', 'J', '.4f')]
    for k, lbl, f in keys:
        print(f"{lbl:14s}{T['outcomes'][k]:{f}}  {D['outcomes'][k]:{f}}  {X['outcomes'][k]:{f}}")
    print(f"{'R_inf':14s}{0:.4f}  {D['R_inf']:.4f}  {X['R_inf']:.2e}")
    print(f"{'E[R_20]':14s}{0:.4f}  {D['asymptotic']['20']:.3e}  {X['asymptotic']['20']:.3e}")
    rows = [f"$\\log A_1$ [--] & ${d['theta_nom'][0]:.3f}$ & ${D['theta_star'][0]:.3f}\\pm{D['ci95_sandwich'][0]:.3f}$ & ${X['theta_star'][0]:.3f}\\pm{X['ci95_sandwich'][0]:.3f}$ \\\\",
            f"$E_1$ [kJ\\,mol$^{{-1}}$] & ${d['theta_nom'][1]:.3f}$ & ${D['theta_star'][1]:.3f}\\pm{D['ci95_sandwich'][1]:.3f}$ & ${X['theta_star'][1]:.3f}\\pm{X['ci95_sandwich'][1]:.3f}$ \\\\",
            f"$\\log A_2$ [--] & ${d['theta_nom'][2]:.3f}$ & ${D['theta_star'][2]:.3f}\\pm{D['ci95_sandwich'][2]:.3f}$ & ${X['theta_star'][2]:.3f}\\pm{X['ci95_sandwich'][2]:.3f}$ \\\\",
            f"$E_2$ [kJ\\,mol$^{{-1}}$] & ${d['theta_nom'][3]:.3f}$ & ${D['theta_star'][3]:.3f}\\pm{D['ci95_sandwich'][3]:.3f}$ & ${X['theta_star'][3]:.3f}\\pm{X['ci95_sandwich'][3]:.3f}$ \\\\",
            r"\hline"]
    for k, lbl, f in keys:
        rows.append(f"{lbl} & ${T['outcomes'][k]:{f}}$ & ${D['outcomes'][k]:{f}}$ & ${X['outcomes'][k]:{f}}$ \\\\")
    rows += [r"\hline",
             f"$\\mathcal{{R}}_\\infty$ [--] & $0$ & ${D['R_inf']:.4f}$ & $\\approx0$ \\\\",
             f"$\\E[\\mathcal{{R}}_n]$, $n=20$ [--] & $0$ & ${D['asymptotic']['20']:.3g}$ & ${X['asymptotic']['20']:.2g}$ \\\\"]
    os.makedirs('tables', exist_ok=True)
    open('tables/cs2_oracle_rows.tex', 'w').write("\n".join(rows))


def seq_tables(name):
    """Summary statistics of a sequential study and the rows of Table 4 (upper part)."""
    d = store.load_json(f'{name}.json')
    reps = d['reps']
    n = len(reps)
    S = {}
    for k in 'abcd':
        r = np.array([x[k]['regret'] for x in reps])
        S[k] = dict(mean=float(r.mean()), mean_ci=boot_ci(r, np.mean), median=float(np.median(r)),
                    median_ci=boot_ci(r), p90=float(np.percentile(r, 90)),
                    E2_mean=float(np.mean([x[k]['E2'] for x in reps])),
                    T_C_mean=float(np.mean([x[k]['T_C'] for x in reps])),
                    tau_mean=float(np.mean([x[k]['tau'] for x in reps])))
        if k in 'bc':
            S[k]['new_above_mean'] = float(np.mean([x[k]['new_above_Ttr'] for x in reps]))
    # Statistics of the diagnosis step and of the second-stage placement of
    # arm (c), quoted in the discussion of the conservative plug-in rule.
    sc = [x['screen'] for x in reps]
    rc = np.array([x['c']['regret'] for x in reps])
    above = np.array([x['c']['new_above_Ttr'] for x in reps])
    tail = dict(
        detection_rate=float(np.mean([s['detected'] for s in sc])),
        T_plug_C=dict(mean=float(np.nanmean([store.nan(s['T_plug_C']) for s in sc])),
                      min=float(np.nanmin([store.nan(s['T_plug_C']) for s in sc])),
                      max=float(np.nanmax([store.nan(s['T_plug_C']) for s in sc]))),
        interval_lo_C=dict(mean=float(np.mean([s['interval_C'][0] for s in sc])),
                           min=float(np.min([s['interval_C'][0] for s in sc]))),
        interval_hi_C=dict(mean=float(np.mean([s['interval_C'][1] for s in sc])),
                           max=float(np.max([s['interval_C'][1] for s in sc]))),
        reps_with_stage2_above=int((above > 0).sum()),
        stage2_above_per_rep=float(above.mean()),
        stage2_above_per_affected_rep=float(above[above > 0].mean()) if (above > 0).any() else 0.0,
        regret_c_no_above=dict(n=int((above == 0).sum()),
                               mean=float(rc[above == 0].mean()) if (above == 0).any() else None,
                               median=float(np.median(rc[above == 0])) if (above == 0).any() else None),
        regret_c_with_above=dict(n=int((above > 0).sum()),
                                 mean=float(rc[above > 0].mean()) if (above > 0).any() else None,
                                 median=float(np.median(rc[above > 0])) if (above > 0).any() else None),
        flagged_mean=float(np.mean([x['c']['n_flag'] for x in reps])),
        # share of repetitions in which the 77.6 C screening condition (in fact
        # below the transition) is flagged by the conservative rule
        flag_776_pct=float(100 * np.mean([any(abs(t - 77.62) < 0.1 for t in x['c']['flagged_C'])
                                          for x in reps])),
        guard_used=int(sum(x['c']['guard_used'] for x in reps)))
    ratios = dict(a_over_c=S['a']['median'] / S['c']['median'],
                  b_over_c=S['b']['median'] / S['c']['median'],
                  c_over_d=S['c']['median'] / S['d']['median'],
                  mean_over_median_c=S['c']['mean'] / S['c']['median'])
    store.save_json(f'{name}_summary.json', dict(arms=S, tail=tail, ratios=ratios, n=n,
                                                 source_meta=d.get('meta'),
                                                 floors=d['fixed']['floors']))
    print(f"\n== sequential study '{name}': {n} repetitions, rule={d['meta']['settings'].get('ttr_rule')}")
    print(f"{'arm':36s}{'mean':>11s}{'median [95% CI]':>34s}{'p90':>11s}{'E2':>7s}")
    for k in 'abcd':
        s = S[k]
        ci = f"{s['median']:.3e} [{s['median_ci'][0]:.2e},{s['median_ci'][1]:.2e}]"
        print(f"{ARMS[k]:36s}{s['mean']:11.3e}{ci:>34s}{s['p90']:11.3e}{s['E2_mean']:7.1f}")
    print(f"median ratios: a/c={ratios['a_over_c']:.0f}  b/c={ratios['b_over_c']:.0f}  "
          f"c/d={ratios['c_over_d']:.2f}   mean/median (c)={ratios['mean_over_median_c']:.1f}")
    for k, v in tail.items():
        print(f"  {k}: {v}")
    os.makedirs('tables', exist_ok=True)
    rows = []
    for k in 'abcd':
        s = S[k]
        ab = f"{s['new_above_mean']:.2f}/{d['meta']['settings']['n_total']-d['meta']['settings']['n0']}" if k in 'bc' else '--'
        rows.append(f"{ARMS[k]} & ${s['mean']:.3e}$ & ${s['median']:.3e}$ & ${s['p90']:.3e}$ & {ab} & ${s['E2_mean']:.1f}$ \\\\")
    open(f'tables/{name}_rows.tex', 'w').write("\n".join(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='cs2_seq')
    a = ap.parse_args()
    if os.path.exists(os.path.join(store.DATA, 'cs2_oracle.json')):
        oracle_tables()
    if os.path.exists(os.path.join(store.DATA, f'{a.seq}.json')):
        seq_tables(a.seq)
