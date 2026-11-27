#!/usr/bin/env python3
"""
CS3 tables and summary statistics, made ONLY from the files in data/ (nothing
is simulated here, so this script runs in seconds and can be repeated freely).

    python tables.py
    python tables.py --src mc_results mc_results_2     # pool several runs

INPUT  -> OUTPUT                                      -> MANUSCRIPT
  data/mc_results.json -> tables/table_arms.tex       -> Table 4, lower part
                          data/mc_summary.json        -> the numbers quoted in the
                                                         text of Section 3.4
  (kinetic constants)  -> tables/table_physics.tex    -> Table 5, kinetics

The summary holds, for every arm: mean, median (with a bootstrap 95%
confidence interval), 90th percentile and maximum of the regret; the median
true nucleated mass fraction; how often the specification is met and by how
much it is crossed; the lack-of-fit test of the final fit; and the number of
fits that did not converge.  Because the regret distributions are skewed, the
median is the main summary (Section 3.1).
"""
import json, os
import numpy as np
from scipy.stats import chi2 as chi2_dist
from cs3.decision import MFRAC_MAX, LAMBDA_M
from cs3.physics import KG, EG, GEXP, KS, ES, BS, KP, EP, BP
from cs3 import store

SPEC_TOL = 1e-9          # numerical guard only
NBOOT = 2000             # bootstrap resamples
NOBS, NPAR = 9, 4        # observations per condition, fitted parameters
LBL = {'a_oneshot_dopt': ('(a) one-shot D-optimal', 'fixed, 8'),
       'b_sequential_dopt': ('(b) sequential D-optimal', '$3+5$, adaptive'),
       'c_sequential_decopt': ('(c) sequential decision-oriented', '$3+5$, adaptive + reuse rule'),
       'd_oracle': ('(d) oracle', 'fixed, 5 at true op.\\ cond.')}


def boot_ci(x, stat=np.median, nboot=NBOOT, seed=0):
    """Bootstrap 95% confidence interval of a statistic (default: the median).

    The bootstrap asks: how much would the statistic change if the Monte Carlo
    study were repeated?  It imitates the repetition by resampling the observed
    values with replacement `nboot` times and takes the central 95% of the
    resulting statistics.  No distributional assumption is needed, which suits
    the skewed regret distributions."""
    rng = np.random.default_rng(seed)
    b = [stat(rng.choice(x, len(x), replace=True)) for _ in range(nboot)]
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


def lack_of_fit(recs, nrep, key='fit', ncond=None):
    """Chi-square lack-of-fit test of the fits of one arm (Section 3.4).

    Question: are the residuals of the fitted model larger than the known
    measurement noise can explain?  With known noise, the weighted sum of
    squared residuals of a CORRECT model follows a chi-square distribution
    whose mean is the number of degrees of freedom (observations minus fitted
    parameters).  A statistic far above that rejects the model.

    The stored fit cost is 0.5 * sum of squared residuals weighted with the
    one-replicate noise, and the data are means of `nrep` replicates, hence
    statistic = 2 * nrep * cost.  `key` selects which stored fit is tested
    ('fit' = final fit, 'fit_screen' = screening fit); `ncond` is the number
    of conditions in that fit (default: the length of the stored design).

    Note what the test can and cannot say: it says that a model is wrong, not
    whether this matters for the decision."""
    stat, dof = [], None
    for r in recs:
        f = (r.get('info') or {}).get(key) or {}
        if f.get('cost') is None:
            continue
        n = ncond if ncond is not None else len(r.get('design') or [])
        dof = NOBS * n - NPAR
        stat.append(2.0 * nrep * f['cost'])
    if not stat:
        return None
    stat = np.array(stat)
    thr = float(chi2_dist.ppf(0.95, dof))          # 95% rejection threshold
    return dict(dof=int(dof), threshold95=thr, stat_median=float(np.median(stat)),
                stat_min=float(stat.min()), reject_pct=float(100 * np.mean(stat > thr)))


def arm_stats(recs, nrep):
    """Summary statistics of one arm over the repetitions."""
    R = np.array([store.nan(r.get('regret')) for r in recs], float)
    M = np.array([store.nan(r.get('Mfrac')) for r in recs], float)
    ok = ~np.isnan(R) & ~np.isnan(M)
    R, M = R[ok], M[ok]
    conv = [((r.get('info') or {}).get('fit') or {}).get('converged') for r in recs]
    cross = M > MFRAC_MAX + SPEC_TOL               # repetitions that cross the specification
    return dict(
        n=int(len(recs)), n_ok=int(ok.sum()), n_failed=int((~ok).sum()),
        mean=float(R.mean()), mean_ci=boot_ci(R, np.mean),
        median=float(np.median(R)), median_ci=boot_ci(R),
        p90=float(np.percentile(R, 90)), max=float(R.max()),
        Mfrac_median_pct=float(np.median(M) * 100),
        spec_met_pct=float(100 * np.mean(~cross)),
        n_cross=int(cross.sum()),
        cross_margin_median_pp=float(np.median((M[cross] - MFRAC_MAX) * 100)) if cross.any() else None,
        cross_margin_max_pp=float(np.max((M[cross] - MFRAC_MAX) * 100)) if cross.any() else None,
        fits_not_converged=int(sum(1 for c in conv if c is False)),
        lack_of_fit=lack_of_fit(recs, nrep),
        lack_of_fit_screen=lack_of_fit(recs, nrep, key='fit_screen', ncond=3))


def sci(x):
    """Number in LaTeX scientific notation."""
    m, e = f"{x:.2e}".split('e')
    return rf"${float(m):.3g}\times10^{{{int(e)}}}$"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', nargs='+', default=['mc_results'],
                    help='one or more data/<src>.json files (repetitions are pooled)')
    a = ap.parse_args()
    d = store.load_json(f'{a.src[0]}.json')
    for extra in a.src[1:]:                     # pool continuation runs
        e = store.load_json(f'{extra}.json')
        for k in d['res']:
            d['res'][k] += e['res'][k]
    res = d['res']
    order = list(LBL)
    nrep = d['meta']['settings']['NREP']           # replicate batches per condition of the run
    S = {a: arm_stats(res[a], nrep) for a in order if a in res}
    med = {a: S[a]['median'] for a in S}
    ratios = {'b_over_c': med['b_sequential_dopt'] / med['c_sequential_decopt'],
              'a_over_c': med['a_oneshot_dopt'] / med['c_sequential_decopt'],
              'c_over_d': med['c_sequential_decopt'] / med['d_oracle']}
    tcT, batchT = d['tc_true'], d['batch_true']
    store.save_json('mc_summary.json', dict(arms=S, median_ratios=ratios,
                                            tc_true=tcT, batch_true=batchT,
                                            source_meta=d.get('meta')))

    os.makedirs('tables', exist_ok=True)
    t9 = [r"\begin{tabular}{lrrrrrr}", r"\hline",
          r"Arm & Structure & Mean $\mathcal{R}$ & Median $\mathcal{R}$ & p90 $\mathcal{R}$ "
          r"& Median $M_{\rm frac}$ & Spec met \\",
          r"    &           & [min] & [min] & [min] & [\%] & [\%] \\", r"\hline"]
    for a in order:
        s = S[a]
        t9.append(f"{LBL[a][0]} & {LBL[a][1]} & {s['mean']:.1f} & {s['median']:.1f} & "
                  f"{s['p90']:.1f} & {s['Mfrac_median_pct']:.2f} & {s['spec_met_pct']:.0f} \\\\")
    t9 += [r"\hline", r"\end{tabular}"]
    open('tables/table_arms.tex', 'w').write("\n".join(t9))

    rows8 = [("growth", r"$k_g$ [$\mu$m min$^{-1}$]", sci(KG)),
             ("", r"$E_g$ [J mol$^{-1}$]", f"{EG:.0f}"), ("", r"$g$ [--]", f"{GEXP}"),
             ("secondary nucl.", r"$k_s$", sci(KS)),
             ("", r"$E_s$ [J mol$^{-1}$]", f"{ES:.0f}"), ("", r"$b_s$ [--]", f"{BS}"),
             ("primary nucl.\\ (missing)", r"$k_p$", sci(KP)),
             ("", r"$E_p$ [J mol$^{-1}$]", f"{EP:.0f}"), ("", r"$b_p$ [--]", f"{BP}")]
    t8 = [r"\begin{tabular}{lll}", r"\hline", r"Mechanism & Parameter & Value \\", r"\hline"]
    t8 += [f"{a} & {b} & {c} \\\\" for a, b, c in rows8] + [r"\hline", r"\end{tabular}"]
    open('tables/table_physics.tex', 'w').write("\n".join(t8))

    n = S[order[0]]['n']
    print(f"\nCS3: {n} repetitions; true optimum t_cool={tcT:.2f} min, batch={batchT:.1f} min, "
          f"lambda={LAMBDA_M:.0f}")
    print(f"{'arm':34s}{'mean':>8s}{'median [95% CI]':>22s}{'p90':>8s}{'medM%':>8s}"
          f"{'spec%':>7s}{'cross':>7s}{'noconv':>8s}")
    for a in order:
        s = S[a]
        ci = f"{s['median']:.2f} [{s['median_ci'][0]:.2f},{s['median_ci'][1]:.2f}]"
        print(f"{LBL[a][0]:34s}{s['mean']:8.2f}{ci:>22s}{s['p90']:8.2f}"
              f"{s['Mfrac_median_pct']:8.2f}{s['spec_met_pct']:7.0f}{s['n_cross']:7d}"
              f"{s['fits_not_converged']:8d}")
    print("\nlack-of-fit test of the final fit (chi-square, known noise):")
    for a in order:
        lf = S[a]['lack_of_fit']
        if lf:
            print(f"  {LBL[a][0]:34s} median statistic {lf['stat_median']:8.0f} at {lf['dof']} d.o.f. "
                  f"(95% threshold {lf['threshold95']:.0f}); rejected in {lf['reject_pct']:.0f}%")
    lf = S['c_sequential_decopt']['lack_of_fit_screen']
    if lf:
        print(f"  screening fit: statistic at least {lf['stat_min']:.0f} at {lf['dof']} d.o.f. "
              f"(95% threshold {lf['threshold95']:.0f}); rejected in {lf['reject_pct']:.0f}%")
    print(f"\nmedian ratios: (b)/(c) = {ratios['b_over_c']:.1f}x   (a)/(c) = {ratios['a_over_c']:.1f}x"
          f"   (c)/(d) = {ratios['c_over_d']:.2f}x")
    print("wrote tables/table_arms.tex, tables/table_physics.tex, data/mc_summary.json")


if __name__ == '__main__':
    main()
