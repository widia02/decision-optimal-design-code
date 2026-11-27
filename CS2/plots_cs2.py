#!/usr/bin/env python3
"""
Figures for CS2, drawn ONLY from the files in data/ (nothing is simulated
here).

    python plots_cs2.py [--seq cs2_seq]

These are plain versions of the manuscript figures: they show the same data,
without the final journal styling.  Output: figures/*.png and *.pdf.

FIGURE FILE                 DATA FILE              MANUSCRIPT
  cs2_arrhenius             cs2_oracle.json        Figure 3  (Arrhenius plot of k2)
  cs2_landscape             cs2_oracle.json        Figure 4  (true objective, recommended points)
  cs2_regret                cs2_oracle.json        Figure 5  (expected regret against n)
  <seq>_regret              <seq>.json             Figure 6  (realized regret of the four arms)
  <seq>_designs             <seq>.json             Figure 7  (placement of the second-stage effort)
  <seq>_optima              <seq>.json             Figure 8  (recommended operating points)
  <seq>_ttr_profile         <seq>.json             not in the manuscript: the profile likelihood
                                                   of the transition temperature in every
                                                   repetition (flat = not identifiable)

Arm colors and markers are the same as in CS3.
"""
import argparse, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs2 import store

OUT = 'figures'
ARM_COL = {'a': '#2166ac', 'b': '#67a9cf', 'c': '#d6604d', 'd': '#1a9850'}
ARM_MRK = {'a': 'o', 'b': '^', 'c': 's', 'd': 'D'}
ARM_LBL = {'a': 'one-shot D-optimal', 'b': 'sequential D-optimal',
           'c': 'sequential decision-oriented', 'd': 'oracle'}
COL_D, COL_DEC = ARM_COL['a'], ARM_COL['c']
PANEL = (5.6, 4.0)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {OUT}/{name}.png/.pdf')


def oracle_figs():
    """Figures 3, 4 and 5: the designs computed with the true response known."""
    d = store.load_json('cs2_oracle.json')
    D, X, Ttr = d['designs']['D'], d['designs']['dec'], d['T_trans'] - 273.15
    # Arrhenius plot
    A = d['arrhenius']; T = np.array(A['T'])
    fig, a = plt.subplots(figsize=PANEL)
    a.semilogy(1000 / T, A['k2_true'], 'k-', lw=2.4, label='true (piecewise)')
    a.semilogy(1000 / T, A['k2_D'], '--', color=COL_D, lw=1.8,
               label=f"fit to D-optimal data ($\\hat E_2$ = {D['theta_star'][3]:.0f})")
    a.semilogy(1000 / T, A['k2_dec'], '--', color=COL_DEC, lw=1.8,
               label=f"fit to decision-optimal data ($\\hat E_2$ = {X['theta_star'][3]:.0f})")
    for dd, c, m in ((D, COL_D, 'o'), (X, COL_DEC, 's')):
        TK = np.array(dd['temps_K'])
        k2 = np.interp(TK, T, A['k2_true'])
        a.scatter(1000 / TK, k2, c=c, marker=m, s=60, zorder=5, edgecolors='w')
    a.axvline(1000 / d['T_trans'], color='.5', ls=':', lw=1.4)
    a.axvline(1000 / d['true_optimum']['T'], color='k', ls='-.', lw=1)
    a.set_xlabel(r'$1000/T$ (K$^{-1}$)'); a.set_ylabel(r'$k_2$ (min$^{-1}$)')
    a.legend(fontsize=7.5); a.grid(alpha=.25, which='both')
    _save(fig, 'cs2_arrhenius')
    # landscape with recommended points
    L = d['landscape']
    fig, a = plt.subplots(figsize=(6.2, 4.3))
    cf = a.contourf(np.array(L['T']) - 273.15, L['tau'], np.array(L['J']), levels=20, cmap='YlOrRd')
    plt.colorbar(cf, ax=a)
    a.axvline(Ttr, color='.5', ls=':', lw=1.6)
    a.plot(d['true_optimum']['T'] - 273.15, d['true_optimum']['tau'], 'k*', ms=14)
    a.plot(D['u_model'][0] - 273.15, D['u_model'][1], 'o', color=COL_D, ms=9, mec='w')
    a.plot(X['u_model'][0] - 273.15, X['u_model'][1], 's', color=COL_DEC, ms=9, mec='w')
    a.set_xlabel(r'temperature ($^\circ$C)'); a.set_ylabel(r'batch time $\tau$ (min)')
    _save(fig, 'cs2_landscape')
    # regret vs n
    n = np.array(d['n_vals'], float)
    fig, a = plt.subplots(figsize=PANEL)
    for dd, c, m, lbl in ((D, COL_D, 'o', 'D-optimal'), (X, COL_DEC, 's', 'decision-optimal')):
        a.plot(n, [dd['asymptotic'][str(int(k))] for k in n], '--', color=c, lw=1.6)
        mm = np.array([dd['mc'][str(int(k))]['mean'] for k in n])
        se = np.array([dd['mc'][str(int(k))]['se'] for k in n])
        a.errorbar(n, mm, yerr=1.96 * se, fmt=m, color=c, capsize=3, label=lbl)
        a.axhline(max(dd['R_inf'], 1e-9), color=c, ls='-.', lw=.9)
    a.set_xscale('log'); a.set_yscale('log')
    a.set_xlabel('replicates per condition $n$'); a.set_ylabel(r'$\mathbb{E}[\mathcal{R}_n]$')
    a.legend(fontsize=8); a.grid(alpha=.25, which='both')
    _save(fig, 'cs2_regret')


def seq_figs(name):
    """Figures 6, 7 and 8 and the profile-likelihood diagnostic of a sequential study."""
    d = store.load_json(f'{name}.json')
    reps = d['reps']; Ttr = d['T_trans_C']
    rj = np.random.default_rng(0)
    # regret per arm
    fig, a = plt.subplots(figsize=PANEL)
    for i, k in enumerate('abcd'):
        r = np.maximum([x[k]['regret'] for x in reps], 1e-9)
        bp = a.boxplot([r], positions=[i], widths=.55, patch_artist=True, showfliers=False)
        bp['boxes'][0].set_facecolor(ARM_COL[k]); bp['boxes'][0].set_alpha(.45)
        a.scatter(i + rj.uniform(-.14, .14, len(r)), r, s=12, color=ARM_COL[k], alpha=.75, zorder=3)
        a.plot([i], [np.mean(r)], 'kD', ms=5, zorder=4)
    a.set_yscale('log'); a.set_xticks(range(4))
    a.set_xticklabels([ARM_LBL[k].replace(' ', '\n', 1) for k in 'abcd'], fontsize=8)
    a.set_ylabel(r'realized regret $\mathcal{R}$')
    _save(fig, f'{name}_regret')
    # stage-2 placement
    fig, axs = plt.subplots(2, 1, figsize=(5.6, 5.0), sharex=True)
    allT = sorted({round(t, 2) for x in reps for k in 'bc' for t in x[k]['new_C']} |
                  {round(t, 2) for t in d['fixed']['xi_a_C'] + d['fixed']['xi_d_C']})
    for a, (k, kf) in zip(axs, (('b', 'a'), ('c', 'd'))):
        cnt = {t: 0 for t in allT}
        for x in reps:
            for t in x[k]['new_C']:
                cnt[round(t, 2)] += 1
        a.bar(list(cnt), np.array(list(cnt.values())) / len(reps), width=4.2,
              color=ARM_COL[k], alpha=.75, label=ARM_LBL[k])
        fx = d['fixed']['xi_a_C'] if kf == 'a' else d['fixed']['xi_d_C']
        a.scatter(fx, np.full(len(fx), a.get_ylim()[1] * 1.02), marker='v', color=ARM_COL[kf],
                  label=ARM_LBL[kf])
        a.axvline(Ttr, color='.5', ls=':', lw=1.6)
        a.axvline(d['true_optimum']['T'] - 273.15, color='k', ls='-.', lw=1)
        a.set_ylabel('picks per repetition'); a.legend(fontsize=7)
    axs[-1].set_xlabel(r'temperature ($^\circ$C)')
    _save(fig, f'{name}_designs')
    # recommended operating points
    fig, a = plt.subplots(figsize=PANEL)
    for k in 'abcd':
        a.scatter([x[k]['T_C'] for x in reps], [x[k]['tau'] for x in reps], marker=ARM_MRK[k],
                  color=ARM_COL[k], s=22, alpha=.8, label=ARM_LBL[k], edgecolors='w', lw=.4)
    a.plot(d['true_optimum']['T'] - 273.15, d['true_optimum']['tau'], 'k*', ms=14)
    a.axvline(Ttr, color='.5', ls=':', lw=1.4)
    a.set_xlabel(r'temperature ($^\circ$C)'); a.set_ylabel(r'batch time $\tau$ (min)')
    a.legend(fontsize=7)
    _save(fig, f'{name}_optima')
    # diagnosis: profile likelihood of T_tr (all repetitions) and the intervals
    fig, a = plt.subplots(figsize=PANEL)
    for x in reps:
        s = x['screen']
        g = np.array(s['profile_grid_C']); ssr = np.array(s['profile_ssr'])
        a.plot(g, d['meta']['settings']['n_rep'] * (ssr - ssr.min()) / d['meta']['settings']['sigma']**2,
               color='.3', lw=.6, alpha=.4)
    # 3.84 = 95% quantile of the chi-square distribution with one degree of
    # freedom: transition temperatures below this line are inside the interval
    a.axhline(3.84, color=ARM_COL['c'], ls='--', lw=1.2)
    a.axvline(Ttr, color='.5', ls=':', lw=1.4)
    a.set_ylim(0, 60)
    a.set_xlabel(r'transition temperature $T_{\rm tr}$ ($^\circ$C)')
    a.set_ylabel('profile likelihood-ratio statistic')
    _save(fig, f'{name}_ttr_profile')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seq', default='cs2_seq')
    a = ap.parse_args()
    if os.path.exists(os.path.join(store.DATA, 'cs2_oracle.json')):
        oracle_figs()
    if os.path.exists(os.path.join(store.DATA, f'{a.seq}.json')):
        seq_figs(a.seq)
