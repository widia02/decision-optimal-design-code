#!/usr/bin/env python3
"""
Run the whole CS1 case study (manuscript Section 3.2): compute -> data/, then
tables and figures.

    python make_all.py
    python make_all.py --only tables,plots      # selected steps only

Steps, in order:
  run     run_cs1.py      all computations (Tables 1 and 2, Figures 1 and 2)
  tables  tables_cs1.py   Table 2 and the numbers quoted in the text
  plots   plots_cs1.py    figures

The whole case takes well under a minute, so the default settings ARE the
manuscript settings (1e6 Monte Carlo samples per point).  The options
--paper and --workers are accepted for consistency with CS2 and CS3 and
change nothing here.
"""
import argparse, subprocess, sys, time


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
    ap.add_argument('--nmc', type=int, default=1_000_000,
                    help='Monte Carlo samples per design and n')
    ap.add_argument('--only', default='run,tables,plots', help='steps to run')
    ap.add_argument('--paper', action='store_true', help='no effect: the defaults are the manuscript settings')
    ap.add_argument('--workers', type=int, default=1, help='no effect: the case runs in seconds')
    a = ap.parse_args()
    steps = [s.strip() for s in a.only.split(',')]
    if 'run' in steps:
        sh(['run_cs1.py', '--nmc', str(a.nmc)])
    if 'tables' in steps:
        sh(['tables_cs1.py'])
    if 'plots' in steps:
        sh(['plots_cs1.py'])
    print("\nDone. Data in data/, tables in tables/, figures in figures/.")


if __name__ == '__main__':
    main()
