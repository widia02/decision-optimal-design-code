#!/usr/bin/env python3
"""
CS3: the two design criteria mapped over the design space (manuscript
Section 3.4, "The two criteria over the design space", Figure 10).

    python make_landscape.py --workers 6

For every cell of a grid of (seed loading C, cooling rate rt), a small local
design of three runs at C with the rates {0.8 rt, rt, 1.25 rt} is evaluated:

  neg_logdet   -log det of its Fisher information: the D-optimal criterion
               (lower = more informative)                 -> Figure 10, upper map
  R_inf        its bias floor, Eq. (14): the regret that remains with infinite
               data when the model is fitted to this design
                                                          -> Figure 10, lower map
  var_only     c^T I^-1 c: the variance term of the decision criterion alone,
               WITHOUT the bias term (Eq. 24).  The text shows that this
               shortcut fails: it prefers the same low-seed region as the
               D-optimal criterion.

The Fisher information and the constraint gradient c are evaluated at the
"screening anchor", the parameters obtained by fitting the model to the
noise-free screening design; this is the information state after screening.

OUTPUT
  data/landscape.json      the three maps, with the fitted parameters (b_s),
                           the recommended cooling time and the fit
                           diagnostics of every cell, and the best cell of
                           each criterion
  data/anchor_stats.json   numbers quoted in the text about the screening
                           anchor: condition number of the Fisher information
                           and how much of its least determined direction is
                           nucleation; how much of the decision-sensitivity
                           vector c lies in the nucleation directions and its
                           alignment (|cos|) with the least determined
                           direction; the D-optimality gap of the screening
                           design to the exhaustive three-point optimum
"""
import argparse, itertools
import numpy as np
from multiprocessing import Pool

from cs3.measure import pseudo_true_full, condition_fim, fisher
from cs3.decision import tc_star, regret, DT, CSEED_OP
from cs3.arms import SCREEN, CANDIDATES, fim_table
from cs3.regret import constraint_gradient
from cs3 import store

CS_GRID = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]       # seed loadings of the map [g/L]
RT_GRID = [0.067, 0.11, 0.17, 0.25, 0.33]      # cooling rates of the map [deg C/min]
LOCAL = [0.8, 1.0, 1.25]                       # rate factors of the local three-run design

_ANCHOR = None


def _init(th_s, c_s, tcT):
    """Give every worker the anchor parameters, the constraint gradient and the
    true optimal cooling time."""
    global _ANCHOR
    _ANCHOR = (np.array(th_s), np.array(c_s), tcT)


def cell(args):
    """Evaluate the three criteria for the local design centered on one cell."""
    C, rt = args
    th_s, c_s, tcT = _ANCHOR
    d = [(C, rt * f) for f in LOCAL]
    row = dict(C=C, rt=rt, design=d)
    try:
        F = sum(condition_fim(c, th_s) for c in d)                 # Fisher information (additive)
        row['neg_logdet'] = float(-np.linalg.slogdet(F)[1])        # D-optimal criterion
        row['var_only'] = float(c_s @ np.linalg.solve(F, c_s))     # c^T I^-1 c, cf. Eq. (24)
    except Exception as e:
        row['neg_logdet'] = row['var_only'] = None
        row['error_fim'] = repr(e)
    try:
        fr = pseudo_true_full(d)                    # pseudo-true parameters, Eq. (12)
        th = fr['x']; tc = tc_star('model', th)     # recommended cooling time; R_inf below, Eq. (14)
        row.update(theta=th, bs=float(th[3]), tc=float(tc),
                   R_inf=float(regret(tc, tc_true=tcT)),
                   fit={k: fr[k] for k in ('cost', 'status', 'nfev', 'converged')})
    except Exception as e:
        row.update(theta=None, bs=None, tc=None, R_inf=None, error_fit=repr(e))
    print(f"  C={C:.1f} rt={rt:.3f}  -logdet={store.nan(row['neg_logdet']):7.2f}  "
          f"b_s={store.nan(row.get('bs')):5.2f}  R_inf={store.nan(row.get('R_inf')):7.2f}",
          flush=True)
    return row


def anchor_stats(th_s, c_s):
    """Statistics of the information after screening.

    The eigenvectors of the Fisher information are the parameter combinations
    the data determine independently; a small eigenvalue marks a poorly
    determined ("sloppy") combination, and the ratio of the largest to the
    smallest eigenvalue is the condition number.  The parameter order is
    (ln kg, g, ln ks, bs), so entries 2 and 3 are the nucleation parameters."""
    F = fisher(SCREEN, th_s)
    ev, V = np.linalg.eigh(F)                  # eigenvalues in ascending order
    v = V[:, 0]                                # least determined direction
    fim = fim_table(th_s)
    best = max(itertools.combinations(CANDIDATES, 3),
               key=lambda d: np.linalg.slogdet(sum(fim[c] for c in d))[1])
    ld = lambda d: float(np.linalg.slogdet(sum(fim[c] for c in d))[1])
    return dict(theta_screen=th_s, eigvals=ev, sloppiest=v,
                cond=float(ev[-1] / ev[0]),
                sloppiest_nucleation_share=float(v[2]**2 + v[3]**2),
                c_dec=c_s, c_nucleation_share=float((c_s[2]**2 + c_s[3]**2) / (c_s @ c_s)),
                abs_cos_c_sloppiest=float(abs(c_s @ v) / np.linalg.norm(c_s)),
                screen_logdet=ld(SCREEN), exhaustive_best=list(best),
                exhaustive_logdet=ld(best), gap_nats=ld(best) - ld(SCREEN))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4, help='parallel processes')
    a = ap.parse_args()
    tcT = tc_star('true')
    fr_s = pseudo_true_full(SCREEN)            # screening anchor: noise-free fit of the screening design
    th_s = fr_s['x']
    c_s = constraint_gradient(th_s)            # c_dec of Eq. (22) at the anchor
    print(f"screening anchor theta = {np.round(th_s, 4)}  (fit cost {fr_s['cost']:.4g}, "
          f"status {fr_s['status']})", flush=True)
    st = anchor_stats(th_s, c_s)
    print(f"  cond(F_screen) = {st['cond']:.3g}, sloppiest nucleation share = "
          f"{st['sloppiest_nucleation_share']:.3f}, c nucleation share = "
          f"{st['c_nucleation_share']:.3f}, |cos| = {st['abs_cos_c_sloppiest']:.4f}, "
          f"SCREEN gap = {st['gap_nats']:.3f} nats", flush=True)
    store.save_json('anchor_stats.json', st, screen=SCREEN)

    cells = [(C, rt) for C in CS_GRID for rt in RT_GRID]
    with Pool(a.workers, initializer=_init, initargs=(th_s.tolist(), c_s.tolist(), tcT)) as pool:
        rows = pool.map(cell, cells)
    ok = [r for r in rows if r.get('R_inf') is not None]
    pick = lambda key: min([r for r in rows if r.get(key) is not None], key=lambda r: r[key])
    bD, bV, bR = pick('neg_logdet'), pick('var_only'), pick('R_inf')
    summary = {k: dict(C=r['C'], rt=r['rt'], R_inf=r.get('R_inf'), bs=r.get('bs'))
               for k, r in (('D_optimal_pick', bD), ('variance_only_pick', bV),
                            ('R_inf_pick', bR))}
    for k, v in summary.items():
        print(f"  {k:20s} C={v['C']} rate={v['rt']}  R_inf={store.nan(v['R_inf']):.2f}  "
              f"b_s={store.nan(v['bs']):.2f}")
    store.save_json('landscape.json',
                    {'C_grid': CS_GRID, 'rt_grid': RT_GRID, 'local_factors': LOCAL,
                     'operating': dict(C=CSEED_OP, rt=DT / tcT), 'theta_anchor': th_s,
                     'c_anchor': c_s, 'rows': rows, 'summary': summary},
                    anchor='pseudo-true fit of SCREEN')


if __name__ == '__main__':
    main()
