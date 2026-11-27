#!/usr/bin/env python3
"""
Figures for CS1, drawn ONLY from data/cs1.json (nothing is simulated here).

    python plots_cs1.py

These are plain versions of the manuscript figures: they show the same data,
without the final journal styling.  Output: figures/*.png and *.pdf.

FIGURE FILE          MANUSCRIPT
  cs1_landscape      Figure 1 (yield of B over the experimental space, with both designs)
  cs1_regret         Figure 2 (expected regret against the number of replicates)
  cs1_sensitivity    not in the manuscript: size of the parameter sensitivity of b
                     over the experimental space; it supports the statement of
                     Section 3.2 that the D-optimal design goes where the
                     sensitivities are large

Colors and markers of the two designs are the same as in CS2 and CS3.
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cs1 import store

OUT = 'figures'
COL_D, COL_DEC = '#2166ac', '#d6604d'       # D-optimal, decision-optimal
PANEL = (5.6, 4.0)


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(f'{OUT}/{name}.{ext}', dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'  wrote {OUT}/{name}.png/.pdf')


def _map(a, d, Z, label, cmap):
    """Filled contour map over (temperature, batch time) with the ridge of
    maximum yield, the operating temperature and the true optimum."""
    m = d['maps']; T = np.array(m['T']) - 273.15; tau = np.array(m['tau'])
    cf = a.contourf(T, tau, np.array(Z), levels=20, cmap=cmap)
    plt.colorbar(cf, ax=a, label=label)
    ridge = np.array(m['ridge'])
    inside = ridge <= tau.max()
    a.plot(T[inside], ridge[inside], 'k--', lw=1.4, label=r'ridge of maximum yield $\tau^*(T)$')
    a.axvline(d['T_op'] - 273.15, color='k', ls=':', lw=1.2, label='operating temperature')
    a.plot(d['T_op'] - 273.15, d['true_optimum']['tau'], '*', color='k', ms=13,
           mec='w', mew=0.8, label='true optimum', zorder=6)
    a.set_xlabel('temperature T (°C)'); a.set_ylabel('batch time τ (min)')
    a.set_ylim(0, tau.max() + 1.0)


def landscape():
    """Figure 1: the two designs on the yield landscape.  A square inside a
    circle is a condition shared by both designs."""
    d = store.load_json('cs1.json')
    fig, a = plt.subplots(figsize=PANEL)
    _map(a, d, d['maps']['yield_b'], 'yield b (–)', 'YlOrBr')
    for key, col, mrk, size, lbl in (('D', COL_D, 'o', 110, 'D-optimal design'),
                                     ('dec', COL_DEC, 's', 42, 'decision-optimal design')):
        P = np.array(d['designs'][key]['points_C'])
        a.scatter(P[:, 0], P[:, 1], s=size, marker=mrk, color=col, edgecolor='w',
                  linewidth=0.9, zorder=5 if key == 'D' else 7, label=lbl, clip_on=False)
    a.legend(fontsize=7, loc='upper right', framealpha=0.92)
    _save(fig, 'cs1_landscape')


def sensitivity():
    """Extra figure: norm of the parameter sensitivity of b."""
    d = store.load_json('cs1.json')
    fig, a = plt.subplots(figsize=PANEL)
    _map(a, d, d['maps']['sens_norm'], r'$\|\partial b/\partial\theta\|$ (–)', 'Blues')
    a.legend(fontsize=7, loc='upper right', framealpha=0.92)
    _save(fig, 'cs1_sensitivity')


def regret():
    """Figure 2: expected regret against n.  Dashed lines: leading-order
    expression Phi_dec / 2n (Eq. 7); markers: Monte Carlo means with 95%
    confidence intervals (smaller than the markers for 1e6 samples)."""
    d = store.load_json('cs1.json')
    n = np.array(d['n_vals'], float)
    fig, a = plt.subplots(figsize=PANEL)
    for key, col, mrk, lbl in (('D', COL_D, 'o', 'D-optimal'),
                               ('dec', COL_DEC, 's', 'decision-optimal')):
        r = d['designs'][key]
        a.loglog(n, r['phi_dec'] / (2 * n), '--', color=col, lw=1.6)
        mean = np.array([r['mc'][str(int(k))]['mean'] for k in n])
        se = np.array([r['mc'][str(int(k))]['se'] for k in n])
        a.errorbar(n, mean, yerr=1.96 * se, fmt=mrk, color=col, ms=6, mec='w', mew=0.7,
                   capsize=2, label=lbl)
    a.set_xlabel('replicates per condition n'); a.set_ylabel('expected regret (–)')
    a.set_xticks(n); a.set_xticklabels([str(int(k)) for k in n])
    a.minorticks_off()
    a.grid(True, which='major', alpha=0.3)
    a.legend(fontsize=8)
    _save(fig, 'cs1_regret')


if __name__ == '__main__':
    landscape()
    sensitivity()
    regret()
