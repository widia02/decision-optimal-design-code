#!/usr/bin/env python3
"""
Run the whole CS3 case study (manuscript Section 3.4): compute -> data/, then
tables and figures.

    python make_all.py --workers 6                 # quick run (100 repetitions)
    python make_all.py --paper --workers 6         # manuscript settings
    python make_all.py --skip-mc                   # reuse data/mc_results.json
    python make_all.py --only landscape,figdata    # selected steps only

Steps, in order:
  figdata    run_figdata.py     data of Figures 9, 11, 12, 13
  landscape  make_landscape.py  the criteria over the design space (Figure 10)
                                and the screening-anchor statistics
  mc         run_mc.py          budget-matched comparison of the four arms
                                (Table 4 lower part, Figure 14)
  tables     tables.py          summary statistics and LaTeX tables
  plots      plots.py           figures

--paper sets the Monte Carlo sizes of the manuscript: 500 repetitions of the
four arms and 1000 samples per n in the rate figures.  All other settings
(budget N = 8, n0 = 3 screening conditions, 20 replicates) are fixed in
cs3/arms.py and cs3/measure.py.
"""
import argparse, subprocess, sys, time

PAPER = dict(nmc=500, rate_nmc=1000, nsamp=1000)   # Monte Carlo sizes used in the manuscript


def sh(args):
    """Run one script of this folder with the current Python and stop if it fails."""
    cmd = [sys.executable] + args
    print(f"\n>>> {' '.join(args)}", flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    print(f"    [{time.time()-t0:.0f}s]", flush=True)
    if r.returncode:
        sys.exit(f"FAILED: {' '.join(args)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nmc', type=int, default=100, help='repetitions of the four arms')
    ap.add_argument('--workers', type=int, default=4, help='parallel processes')
    ap.add_argument('--rate-nmc', type=int, default=200, help='MC samples per n (rate figures)')
    ap.add_argument('--nsamp', type=int, default=1000, help='samples for the direct estimate of K')
    ap.add_argument('--skip-mc', action='store_true', help='do not rerun the four arms')
    ap.add_argument('--only', default='figdata,landscape,mc,tables,plots', help='steps to run')
    ap.add_argument('--paper', action='store_true',
                    help='use the Monte Carlo sizes of the manuscript')
    a = ap.parse_args()
    if a.paper:
        a.nmc, a.rate_nmc, a.nsamp = PAPER['nmc'], PAPER['rate_nmc'], PAPER['nsamp']
    steps = [s.strip() for s in a.only.split(',')]
    w = str(a.workers)
    if 'figdata' in steps:
        sh(['run_figdata.py', '--workers', w, '--nmc', str(a.rate_nmc), '--nsamp', str(a.nsamp)])
    if 'landscape' in steps:
        sh(['make_landscape.py', '--workers', w])
    if 'mc' in steps and not a.skip_mc:
        sh(['run_mc.py', '--nmc', str(a.nmc), '--workers', w])
    if 'tables' in steps:
        sh(['tables.py'])
    if 'plots' in steps:
        sh(['plots.py'])
    print("\nDone. Data in data/, tables in tables/, figures in figures/.")


if __name__ == '__main__':
    main()
