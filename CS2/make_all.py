#!/usr/bin/env python3
"""
Run the whole CS2 case study (manuscript Section 3.3): compute -> data/, then
tables and figures.

    python make_all.py --workers 6                 # quick run (100 repetitions)
    python make_all.py --paper --workers 6         # manuscript settings
    python make_all.py --only seq,tables,plots     # selected steps only

Steps, in order:
  oracle   run_oracle.py       designs with the true response known
                               (Table 3, Figures 3-5)
  seq      run_sequential.py   budget-matched comparison of the four arms
                               (Table 4 upper part, Figures 6-8)
  tables   tables_cs2.py       summary statistics and LaTeX table rows
  plots    plots_cs2.py        figures

--paper sets the Monte Carlo sizes of the manuscript: 1000 repetitions of the
sequential study and 2000 samples per n in the oracle part.  All other
settings (budget N = 8, n0 = 3 screening conditions, 50 replicates) are the
defaults of the scripts.
"""
import argparse, subprocess, sys, time

PAPER = dict(nmc=1000, oracle_nmc=2000)        # Monte Carlo sizes used in the manuscript


def sh(args):
    """Run one script of this folder with the current Python and stop if it fails."""
    print(f"\n>>> {' '.join(args)}", flush=True)
    t0 = time.time()
    r = subprocess.run([sys.executable] + args)
    print(f"    [{time.time()-t0:.0f}s]", flush=True)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmc', type=int, default=100, help='repetitions of the sequential study')
    ap.add_argument('--oracle-nmc', type=int, default=200, help='MC samples per n, oracle part')
    ap.add_argument('--workers', type=int, default=4, help='parallel processes')
    ap.add_argument('--only', default='oracle,seq,tables,plots', help='steps to run')
    ap.add_argument('--paper', action='store_true',
                    help='use the Monte Carlo sizes of the manuscript')
    a = ap.parse_args()
    if a.paper:
        a.nmc, a.oracle_nmc = PAPER['nmc'], PAPER['oracle_nmc']
    steps = [s.strip() for s in a.only.split(',')]
    w = str(a.workers)
    if 'oracle' in steps:
        sh(['run_oracle.py', '--workers', w, '--nmc', str(a.oracle_nmc)])
    if 'seq' in steps:
        sh(['run_sequential.py', '--nmc', str(a.nmc), '--workers', w])
    if 'tables' in steps:
        sh(['tables_cs2.py'])
    if 'plots' in steps:
        sh(['plots_cs2.py'])
    print("\nDone. Data in data/, tables in tables/, figures in figures/.")


if __name__ == '__main__':
    main()
