#!/usr/bin/env python3
"""
Figures for CS3, drawn ONLY from the files in data/ (nothing is simulated
here).

    python plots.py            # draws every figure whose data file exists

These are plain versions of the manuscript figures: they show the same data,
without the final journal styling.  Output: figures/*.png and *.pdf.

FIGURE FILE            DATA FILE           MANUSCRIPT
  cs3_physics_a        physics.json        Figure 9, upper part (supersaturation profiles)
  cs3_physics_b        physics.json        Figure 9, lower part (primary share of the nuclei)
  cs3_landscape_a      landscape.json      Figure 10, upper map (D-optimal criterion)
  cs3_landscape_b      landscape.json      Figure 10, lower map (bias term R_inf)
  cs3_landscape_c      landscape.json      variance term alone (discussed in the text)
  cs3_boundary         boundary.json       Figure 11 (constraint boundary of the fitted models)
  cs3_rate_ws          rate_ws.json        Figure 12 (1/sqrt(n) rate, well-specified control)
  cs3_rate             rate.json           Figure 13 (regret against n under structural error)
  cs3_arms_a           mc_results.json     Figure 14, upper part (realized regret)
  cs3_arms_b           mc_results.json     Figure 14, lower part (true M_frac at the recommendation)

Arm colors and markers are the same as in CS2.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs3 import store

OUT = 'figures'
# one palette for both case studies: (a) one-shot D-opt, (b) sequential D-opt,
# (c) sequential decision-oriented, (d) oracle
ARM_COL = {'a': '#2166ac', 'b': '#67a9cf', 'c': '#d6604d', 'd': '#1a9850'}
ARM_MRK = {'a': 'o', 'b': '^', 'c': 's', 'd': 'D'}
ARM_LBL = {'a': 'one-shot D-optimal', 'b': 'sequential D-optimal',
           'c': 'sequential decision-oriented', 'd': 'oracle'}
KEY = {'a_oneshot_dopt': 'a', 'b_sequential_dopt': 'b', 'c_sequential_decopt': 'c',
       'd_oracle': 'd', 'b_screen_plus_dopt5': 'b'}
PANEL = (5.6, 4.0)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {OUT}/{name}.png/.pdf')


def _have(name):
    return os.path.exists(os.path.join(store.DATA, name))


def physics():
    """Figure 9: supersaturation profiles and the primary share of the nuclei."""
    d = store.load_json('physics.json')
    fig, a = plt.subplots(figsize=PANEL); a2 = a.twinx()
    for tr, c in zip(d['trajectories'], ['#d6604d', '#2166ac', '#1a9850']):
        t = np.array(tr['t']) / 60
        a.plot(t, tr['T'], '--', color=c, lw=1.2, alpha=.6)
        a2.plot(t, tr['sigma'], '-', color=c, lw=2,
                label=f"{tr['tcool']:.0f} min: $M_{{\\rm frac}}$ = {tr['Mfrac']*100:.1f}%")
    a.set_xlabel('time (h)'); a.set_ylabel(r'temperature ($^\circ$C), dashed')
    a2.set_ylabel(r'supersaturation $\sigma$, solid'); a2.legend(fontsize=8)
    _save(fig, 'cs3_physics_a')
    fig, a = plt.subplots(figsize=PANEL)
    L = d['loading']
    a.semilogx([r['C'] for r in L], [r['primary_share'] for r in L], 'o-', color='#7b3294', lw=2)
    a.axvline(d['C_op'], color='k', ls='--', lw=1)
    a.set_xlabel(r'seed loading $C_{\rm seed}$ (g L$^{-1}$)')
    a.set_ylabel('primary share of nucleated particles')
    _save(fig, 'cs3_physics_b')


def boundary():
    """Figure 11: nucleated mass fraction against cooling time; markers on the
    specification line are the recommended cooling times, the star the true optimum."""
    d = store.load_json('boundary.json')
    fig, a = plt.subplots(figsize=PANEL)
    t = np.array(d['tgrid'])
    a.plot(t, np.array(d['true']) * 100, 'k-', lw=2.4, label='true process')
    for name, m in d['models'].items():
        k = KEY[name]
        a.plot(t, np.array(m['curve']) * 100, '--', color=ARM_COL[k], lw=1.8,
               label=f"model fitted to {ARM_LBL[k] if k != 'b' else 'screening + D-opt'} design")
        if m['tc'] is not None:
            a.plot([m['tc']], [d['spec'] * 100], 'v', color=ARM_COL[k], ms=8)
    a.axhline(d['spec'] * 100, color='.4', ls=':', lw=1.2)
    a.plot([d['tc_true']], [d['spec'] * 100], 'k*', ms=14)
    a.set_xlabel(r'cooling time $t_{\rm cool}$ (min)'); a.set_ylabel(r'$M_{\rm frac}$ (%)')
    a.set_xlim(t[0], 250); a.legend(fontsize=7.5)
    _save(fig, 'cs3_boundary')


def _edges(v):
    v = np.asarray(v, float); mid = (v[1:] + v[:-1]) / 2
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])


def landscape():
    """Figure 10: the criteria over the design space.  White star: best cell of the
    criterion; white circle: operating condition."""
    d = store.load_json('landscape.json')
    Cs, rt = d['C_grid'], d['rt_grid']
    for key, cm, name in (('neg_logdet', 'viridis_r', 'cs3_landscape_a'),
                          ('R_inf', 'magma_r', 'cs3_landscape_b'),
                          ('var_only', 'cividis_r', 'cs3_landscape_c')):
        M = np.full((len(Cs), len(rt)), np.nan)
        for r in d['rows']:
            if r.get(key) is not None:
                M[Cs.index(r['C']), rt.index(r['rt'])] = r[key]
        fig, a = plt.subplots(figsize=PANEL)
        im = a.pcolormesh(_edges(rt), _edges(Cs), M, cmap=cm, shading='flat')
        plt.colorbar(im, ax=a)
        j, i = np.unravel_index(np.nanargmin(M), M.shape)
        a.plot(rt[i], Cs[j], 'w*', ms=16, mec='k')
        a.plot([d['operating']['rt']], [d['operating']['C']], 'wo', ms=8, mec='k')
        a.set_xlabel(r'cooling rate ($^\circ$C min$^{-1}$)')
        a.set_ylabel(r'$C_{\rm seed}$ (g L$^{-1}$)')
        _save(fig, name)


def rate_ws():
    """Figure 12: regret against n in the well-specified control, with K / sqrt(n)."""
    d = store.load_json('rate_ws.json')
    ns = np.array(d['ns'], float)
    m = np.array([d['mc'][str(int(n))]['mean'] for n in ns])
    se = np.array([d['mc'][str(int(n))]['se'] for n in ns])
    fig, a = plt.subplots(figsize=PANEL)
    a.errorbar(ns, m, yerr=1.96 * se, fmt='o', color=ARM_COL['d'], capsize=3,
               label='Monte Carlo (95% CI)')
    a.loglog(ns, d['K_direct'] / np.sqrt(ns), '--', color='k', lw=1.5, label=r'$K/\sqrt{n}$, direct')
    a.loglog(ns, d['K_formula'] / np.sqrt(ns), ':', color='k', lw=1.5, label=r'$K/\sqrt{n}$, formula')
    a.set_xlabel('replicates per condition $n$'); a.set_ylabel(r'$\mathbb{E}[\mathcal{R}_n]$ (min)')
    a.legend(fontsize=8); a.grid(alpha=.25, which='both')
    _save(fig, 'cs3_rate_ws')


def rate():
    """Figure 13: regret against n under structural error; dashed: R_inf + K / sqrt(n)
    (Eq. 25); dash-dotted: bias floors R_inf."""
    d = store.load_json('rate.json')
    ns = np.array(d['ns'], float)
    fig, a = plt.subplots(figsize=PANEL)
    for name, v in d['designs'].items():
        k = KEY[name]; c = ARM_COL[k]
        m = np.array([v['mc'][str(int(n))]['mean'] for n in ns])
        se = np.array([v['mc'][str(int(n))]['se'] for n in ns])
        a.errorbar(ns, m, yerr=1.96 * se, fmt=ARM_MRK[k], color=c, capsize=3, ms=6,
                   label=f"{name}: MC")
        a.plot(ns, v['R_inf'] + v['K_direct'] / np.sqrt(ns), '--', color=c, lw=1.4)
        a.axhline(v['R_inf'], color=c, ls='-.', lw=.9)
    a.set_xscale('log'); a.set_yscale('log')
    a.set_xlabel('replicates per condition $n$'); a.set_ylabel(r'$\mathbb{E}[\mathcal{R}_n]$ (min)')
    a.legend(fontsize=7); a.grid(alpha=.25, which='both')
    _save(fig, 'cs3_rate')


def arms():
    """Figure 14: realized regret of the four arms, and the true nucleated mass
    fraction at their recommendations against the 5% specification."""
    d = store.load_json('mc_results.json')
    order = ['a_oneshot_dopt', 'b_sequential_dopt', 'c_sequential_decopt', 'd_oracle']
    rj = np.random.default_rng(0)
    fig, a = plt.subplots(figsize=PANEL)
    for i, arm in enumerate(order):
        k = KEY[arm]
        R = np.array([store.nan(r.get('regret')) for r in d['res'][arm]], float)
        R = R[~np.isnan(R)]
        bp = a.boxplot([R], positions=[i], widths=.55, patch_artist=True, showfliers=False)
        bp['boxes'][0].set_facecolor(ARM_COL[k]); bp['boxes'][0].set_alpha(.45)
        a.scatter(i + rj.uniform(-.14, .14, len(R)), R, s=12, color=ARM_COL[k], alpha=.7, zorder=3)
        a.plot([i], [R.mean()], 'kD', ms=5, zorder=4)
    a.set_yscale('symlog', linthresh=1); a.set_xticks(range(4))
    a.set_xticklabels([ARM_LBL[KEY[o]].replace(' ', '\n', 1) for o in order], fontsize=8)
    a.set_ylabel(r'realized regret $\mathcal{R}$ (min)')
    _save(fig, 'cs3_arms_a')
    fig, a = plt.subplots(figsize=PANEL)
    for i, arm in enumerate(order):
        k = KEY[arm]
        M = np.array([store.nan(r.get('Mfrac')) for r in d['res'][arm]], float) * 100
        a.scatter(i + rj.uniform(-.14, .14, len(M)), M, s=14, color=ARM_COL[k], alpha=.75)
    a.axhline(5.0, color='k', ls='--', lw=1.2)
    a.set_xticks(range(4))
    a.set_xticklabels([ARM_LBL[KEY[o]].replace(' ', '\n', 1) for o in order], fontsize=8)
    a.set_ylabel(r'true $M_{\rm frac}$ at the recommendation (%)')
    _save(fig, 'cs3_arms_b')


FIGS = [('physics.json', physics), ('boundary.json', boundary), ('landscape.json', landscape),
        ('rate_ws.json', rate_ws), ('rate.json', rate), ('mc_results.json', arms)]

if __name__ == '__main__':
    for f, fn in FIGS:
        if _have(f):
            fn()
        else:
            print(f'  (skipped: data/{f} not found)')
