#!/usr/bin/env python3
"""
CS1 tables, made ONLY from data/cs1.json (nothing is simulated here).

    python tables_cs1.py

INPUT -> OUTPUT                                   -> MANUSCRIPT
  data/cs1.json -> tables/cs1_table2_rows.tex     -> Table 2
                   printed summary                -> the numbers quoted in the
                                                     text of Section 3.2

Table 2 has two kinds of rows.  The parameter estimates and their confidence
intervals come from ONE simulated data set, so they would change with another
noise realization.  The last three rows (information determinant, decision
criterion Phi_dec, expected regret) are evaluated at the true parameters and
do not depend on the realization.
"""
import os
import numpy as np
from cs1 import store

NAMES = ['log A1', 'E1', 'log A2', 'E2']
TEX = [r'$\log A_1$ [--]', r'$E_1$ [kJ\,mol$^{-1}$]', r'$\log A_2$ [--]', r'$E_2$ [kJ\,mol$^{-1}$]']


def sci(x, nd=2):
    """Number in LaTeX scientific notation."""
    e = int(np.floor(np.log10(abs(x))))
    return f"${x / 10**e:.{nd}f}\\times10^{{{e}}}$"


def main():
    d = store.load_json('cs1.json')
    D, X = d['designs']['D'], d['designs']['dec']
    th = d['theta_true']; n = D['table']['n']
    o = d['true_optimum']
    print(f"\ntrue optimum: tau* = {o['tau']:.2f} min, J* = {o['J']:.4f};  H = {d['H']:.4f}")
    print(f"B = {np.round(d['B'], 5)};  diag(G_dec) = {np.round(d['Gdec_diag'], 5)}")
    for k, r in (('D-optimal', D), ('decision-optimal', X)):
        print(f"{k:17s}: {[(round(T, 1), round(t, 2)) for T, t in r['points_C']]}  "
              f"log det I = {r['log_det']:.2f}")
    print(f"det I ratio (D-optimal / decision-optimal) = {D['det'] / X['det']:.2f}")

    print(f"\nTable 2 (one simulated data set, n = {n} replicates per condition)")
    print(f"{'':10s}{'true':>10s}{'D-optimal':>24s}{'decision-optimal':>24s}   narrower")
    rows = []
    for j in range(4):
        cd, cx = D['table']['ci95'][j], X['table']['ci95'][j]
        better = 'D-optimal' if cd < cx else 'decision-optimal'
        print(f"{NAMES[j]:10s}{th[j]:10.4f}{D['table']['theta_hat'][j]:14.4f} +- {cd:<7.4f}"
              f"{X['table']['theta_hat'][j]:14.4f} +- {cx:<7.4f}  {better}")
        rows.append(f"{TEX[j]} & {th[j]:.4f} & ${D['table']['theta_hat'][j]:.4f} \\pm {cd:.4f}$ & "
                    f"${X['table']['theta_hat'][j]:.4f} \\pm {cx:.4f}$ & "
                    f"{'$\\xi_D$' if cd < cx else '$\\xi_{\\rm dec}$'} \\\\")
    print(f"{'det I':10s}{'':10s}{D['det']:24.3e}{X['det']:24.3e}")
    print(f"{'Phi_dec':10s}{'':10s}{D['phi_dec']:24.3e}{X['phi_dec']:24.3e}")
    print(f"{'E[R_n]':10s}{'':10s}{D['expected_regret_n_table']:24.3e}"
          f"{X['expected_regret_n_table']:24.3e}   (n = {n})")
    rows.append(f"$\\det I(\\xi,\\theta)$ [--] & -- & {sci(D['det'])} & {sci(X['det'])} & $\\xi_D$ \\\\")
    rows.append(f"$\\Phi_{{\\rm dec}}(\\xi)$ [--] & -- & {sci(D['phi_dec'])} & {sci(X['phi_dec'])} & "
                f"$\\xi_{{\\rm dec}}$ \\\\")
    rows.append(f"$\\mathbb{{E}}[\\mathcal{{R}}_n]$, $n={n}$ [--] & -- & "
                f"{sci(D['expected_regret_n_table'])} & {sci(X['expected_regret_n_table'])} & "
                f"$\\xi_{{\\rm dec}}$ \\\\")
    print(f"\nPhi_dec ratio = {d['phi_dec_ratio']:.3f}: the D-optimal design has a "
          f"{100 * (d['phi_dec_ratio'] - 1):.0f}% higher expected regret")
    for k, r in (('D-optimal', D), ('decision-optimal', X)):
        f = r['table']['fit']
        print(f"fit, {k:17s}: converged = {f['converged']}, largest difference between the "
              f"{f['n_starts']} starting points = {f['theta_spread']:.1e}; "
              f"decision tau = {r['table']['tau_hat']:.4f} min, regret = {r['table']['regret']:.2e}")

    print("\nMonte Carlo check of the expected regret (Figure 2)")
    print(f"{'n':>5s}{'D-opt MC':>13s}{'Eq. (7)':>12s}{'dev':>8s}{'dec-opt MC':>14s}{'Eq. (7)':>12s}{'dev':>8s}")
    for nn in d['n_vals']:
        a, b = D['mc'][str(nn)], X['mc'][str(nn)]
        print(f"{nn:5d}{a['mean']:13.4e}{a['asymptotic']:12.4e}{100*a['rel_dev']:+7.2f}%"
              f"{b['mean']:14.4e}{b['asymptotic']:12.4e}{100*b['rel_dev']:+7.2f}%")
    print(f"largest deviation: {100 * d['mc_worst_rel_dev']:.2f}%")

    os.makedirs('tables', exist_ok=True)
    with open('tables/cs1_table2_rows.tex', 'w') as fh:
        fh.write('\n'.join(rows) + '\n')
    print("\nwrote tables/cs1_table2_rows.tex")


if __name__ == '__main__':
    main()
