# Decision-optimal experiment design: code for the case studies

Code accompanying the manuscript

> D. Wiederschitz, B. B. Kiss, E. A. Kovács, B. Szilágyi,
> *Decision-Optimal Experiment Design for Kinetic Process Models: A Regret-Based Framework.*

It reproduces the three case studies:

| Folder | Case study | Manuscript |
|---|---|---|
| `CS1/` | Consecutive reaction A → B → C with a correctly specified model (closed form) | Section 3.2, Tables 1 and 2, Figures 1 and 2 |
| `CS2/` | Consecutive reaction A → B → C with an unmodeled kinetic transition | Section 3.3, Tables 3 and 4 (upper part), Figures 3 to 8 |
| `CS3/` | Seeded cooling crystallization with a missing nucleation mechanism and an active quality constraint | Section 3.4, Tables 4 (lower part) and 5, Figures 9 to 14 |

Equation, figure, table and algorithm numbers in this README and in the code
comments refer to the manuscript version of 26 November 2026.

## The idea in five sentences

A kinetic model is fitted to experiments and then used to choose operating
conditions. Classical experiment design (D-optimality) places the experiments
where the parameters are estimated most precisely. This code places them where
the *decision* comes out best: it minimizes the expected **regret**, the process
performance lost by operating at the model-based optimum instead of the true
one. When the model is structurally wrong, the two goals lead to different
experiments, because the most informative conditions tend to be those where a
simplified model fails. Each case study simulates complete workflows (design,
experiments, fit, decision) on a process whose truth is known, so that the
regret of every decision can be measured exactly.

## If you are new to the statistics

The code is commented for chemical engineers, not for statisticians.

- [`docs/STATISTICS_PRIMER.md`](docs/STATISTICS_PRIMER.md) explains every
  statistical term used (Fisher information, pseudo-true parameters, sandwich
  covariance, profile likelihood, lack-of-fit test, bootstrap, ...) in plain
  language, with the place where it appears in the code.
- [`docs/EQUATION_MAP.md`](docs/EQUATION_MAP.md) links every equation, algorithm
  step, figure and table of the manuscript to the function, script and data file
  that implements or produces it.
- Every function starts with a description of what it computes and which
  equation it implements; the lines that carry an equation are marked with its
  number.

Suggested reading order:

1. `CS1/cs1/core.py` from top to bottom. It is the shortest and follows
   Algorithm 1 step by step; everything is in closed form, and the function
   `self_checks` compares each formula with a numerical evaluation.
2. `CS2/cs2/core.py` (structural model error: pseudo-true parameters, sandwich
   covariance, extended criterion, diagnosis of the screening data), then
   `CS2/run_sequential.py` (the four workflows).
3. The `CS3/cs3/` modules in the order `physics`, `measure`, `decision`,
   `regret`, `arms` (ODE model, active constraint).

## Installation

Python 3.10 or newer with NumPy, SciPy and Matplotlib:

    pip install -r requirements.txt

Tested with Python 3.13, NumPy 2.5 and SciPy 1.18. No other dependencies, no
compilation.

## Running

Each case study is run from its own folder. `make_all.py` runs all steps in
order; every step can also be run on its own.

**Quick run** (reduced Monte Carlo sizes in CS2 and CS3; enough to see every
result):

    cd CS1
    python make_all.py

    cd CS2
    python make_all.py --workers 6

    cd CS3
    python make_all.py --workers 6

**Manuscript settings** (the Monte Carlo sizes used for the tables and figures;
CS1 runs in seconds and always uses them):

    cd CS2
    python make_all.py --paper --workers 6

    cd CS3
    python make_all.py --paper --workers 6

Set `--workers` to the number of processor cores you want to use.

Approximate computing effort, as time on ONE processor core (the Monte Carlo
parts scale with the number of workers; rough estimates):

| Step | Quick run | `--paper` |
|---|---|---|
| CS1, everything (`make_all.py`) | 10 s | 10 s |
| CS2 oracle part (`run_oracle.py`) | under 1 min | 2 min |
| CS2 four arms (`run_sequential.py`) | 5 min (100 repetitions) | 45 min (1000 repetitions) |
| CS3 figure data (`run_figdata.py`) | 35 min | 2 h |
| CS3 design-space maps (`make_landscape.py`) | 10 min | 10 min |
| CS3 four arms (`run_mc.py`) | 2.5 h (100 repetitions) | 12.5 h (500 repetitions) |

Tables and figures take seconds. They are made only from the stored results,
so they can be redone at any time without repeating a simulation.

### What each script does

`CS1/`

| Script | Computes | Output |
|---|---|---|
| `run_cs1.py` | True optimum, decision information matrix, self-checks of the closed forms, exhaustive search for both designs, one simulated data set with its fit, Monte Carlo check of the expected regret, maps over the experimental space | `data/cs1.json` |
| `tables_cs1.py` | Table 2 and the numbers quoted in the text | `tables/` |
| `plots_cs1.py` | Figures 1 and 2 (plain versions) and a sensitivity map | `figures/` |

`CS2/`

| Script | Computes | Output |
|---|---|---|
| `run_oracle.py` | D-optimal and decision-optimal four-temperature designs with the true response known; pseudo-true parameters, process outcomes, expected regret against the number of replicates | `data/cs2_oracle.json` |
| `run_sequential.py` | The four budget-matched workflows over many noise realizations | `data/cs2_seq.json`, `data/cs2_seq.csv` |
| `tables_cs2.py` | Summary statistics and LaTeX rows of Tables 3 and 4 | `data/cs2_seq_summary.json`, `tables/` |
| `plots_cs2.py` | Figures 3 to 8 (plain versions) | `figures/` |

`CS3/`

| Script | Computes | Output |
|---|---|---|
| `run_figdata.py` | Data of Figures 9, 11, 12, 13 (process physics, constraint boundary of the fitted models, regret against the number of replicates) | `data/physics.json`, `boundary.json`, `rate_ws.json`, `rate.json` |
| `make_landscape.py` | The D-optimal criterion and the bias term over the design space (Figure 10); statistics of the information after screening | `data/landscape.json`, `anchor_stats.json` |
| `run_mc.py` | The four budget-matched workflows over many noise realizations | `data/mc_results.json`, `data/mc_results.csv` |
| `tables.py` | Summary statistics, lack-of-fit tests, LaTeX tables | `data/mc_summary.json`, `tables/` |
| `plots.py` | Figures 9 to 14 (plain versions) | `figures/` |

Useful options:

- `run_sequential.py --sweep 2,3,4,5 --nmc 30` varies the number of screening
  conditions n0 (CS2).
- `run_sequential.py --ttr-rule point` uses the profile minimizer instead of the
  conservative end of the interval as the plug-in transition temperature (CS2);
  it shows why the conservative rule of Algorithm 2 is needed.
- `run_mc.py --start 500 --nmc 500 --out mc_results_2` continues a run with new
  repetitions, and `tables.py --src mc_results mc_results_2` pools the files
  (CS3). `run_sequential.py` has the same `--start` and `--out` options.

The figures are plain versions of the manuscript figures: the same data without
the journal styling.

## Folder layout

    README.md
    LICENSE
    CITATION.cff
    requirements.txt
    docs/
        STATISTICS_PRIMER.md     the statistics in plain language
        EQUATION_MAP.md          manuscript equations, figures, tables -> code
    CS1/
        make_all.py              runs everything
        run_cs1.py               all computations of the case study
        tables_cs1.py            Table 2 and summary
        plots_cs1.py             figures
        cs1/
            core.py              all computations (closed form)
            store.py             reading and writing of result files
    CS2/
        make_all.py              runs everything
        run_oracle.py            part 1: designs with the true response known
        run_sequential.py        part 2: the four workflows
        tables_cs2.py            tables and summary statistics
        plots_cs2.py             figures
        cs2/
            core.py              all computations of the case study
            store.py             reading and writing of result files
    CS3/
        make_all.py              runs everything
        run_figdata.py           data of Figures 9, 11, 12, 13
        make_landscape.py        data of Figure 10
        run_mc.py                the four workflows
        tables.py                tables and summary statistics
        plots.py                 figures
        cs3/
            physics.py           true process and model (method of moments)
            measure.py           measurements, fitting, Fisher information
            decision.py          constrained decision, penalized loss, regret
            regret.py            regret at the active constraint, sandwich covariance
            arms.py              the four workflows
            store.py             reading and writing of result files

Running the scripts creates `data/`, `tables/` and `figures/` inside each
case-study folder.

## The four workflows ("arms")

CS2 and CS3 compare the same four workflows at an equal experimental
budget of N = 8 conditions, of which the sequential ones spend n0 = 3 on
screening (Section 3.1 of the manuscript):

| Arm | Workflow |
|---|---|
| (a) one-shot D-optimal | all conditions designed at once for parameter precision |
| (b) sequential D-optimal | D-optimal screening, refit, remaining conditions D-optimal at the refit; all data fitted at face value |
| (c) sequential decision-oriented | the same screening, diagnosis of the model error, remaining conditions placed for the decision, refit without the contaminated screening data (Algorithm 2) |
| (d) oracle | fixed design computed with knowledge of the true process; a reference, not a usable workflow |

Arms (b) and (c) share the screening data and the adaptivity; they differ only
in how the second-stage conditions are chosen. The regret of every arm is
evaluated on the true process.

## Result files

All result files are JSON. Each begins with a `meta` block: creation time, a
hash of the code that produced it, library versions and all settings of the
run. Undefined numbers (NaN, infinity) are stored as `null`. In the CS2 files,
temperatures are in °C unless the key ends in `_K`.

### CS1

- `cs1.json`: `true_optimum`; `H`, `B`, `Gdec` (Eqs. 3, 4, 6); `checks`
  (relative differences between the closed forms and their numerical
  counterparts); `designs.D` and `designs.dec`, each with `points_C`
  (temperature in °C, batch time in min), `fisher`, `log_det`, `det`,
  `phi_dec`, `expected_regret_n_table`, `table` (the simulated data set of
  Table 2: `theta_hat`, `ci95`, fit diagnostics, the resulting decision
  `tau_hat` and its `regret`) and `mc[n]` (`mean`, `se`, `asymptotic`,
  `rel_dev`); `phi_dec_ratio`; `maps` (yield, sensitivity norm and ridge over
  the experimental space).

### CS2

- `cs2_oracle.json`: `true_optimum`; `designs.D` and `designs.dec`, each with
  `temps_C`, `theta_star` (pseudo-true parameters), `ci95_sandwich`,
  `ci95_fisher`, `Sigma_sandwich`, `Gdec`, `u_model` (recommended operating
  point), `outcomes` (`T_C`, `tau`, `b`, `XA`, `SB`, `cost_T`, `cost_tau`, `J`,
  `regret`), `R_inf`, `phi_var`, `asymptotic[n]` (Eq. 15), `mc[n]` (`samples`,
  `mean`, `se`, `median`); `arrhenius` (curves of Figure 3); `landscape`
  (objective grid of Figure 4).
- `cs2_seq.json`: `fixed` (screening design, designs of arms a and d, their
  bias floors); `reps[]`, one entry per repetition with `screen` (screening
  data, fitted model, `detected`, test statistic `stat`, plug-in transition
  `T_plug_C`, profile minimizer `T_min_C`, `interval_C`, profile grid and
  values) and one record per arm `a`..`d` (`theta`, `E2`, `u`, `T_C`, `tau`,
  `J_true`, `regret`, `design_C`); arms b and c add `new_C` and
  `new_above_Ttr`; arm c adds `flagged_C`, `n_flag`, `guard_used` and
  `greedy_steps`. `cs2_seq.csv` holds one row per repetition and arm.
- `cs2_seq_summary.json`: per-arm statistics with bootstrap confidence
  intervals, ratios of medians, and the statistics of the diagnosis step.

### CS3

- `mc_results.json`: `res[arm]` is a list of repetitions, each with `design`
  (list of [seed loading, cooling rate]), `theta` ([ln kg, g, ln ks, bs]), `tc`
  (recommended cooling time), `regret`, `Mfrac`, `Lmean`, `batch`, `feasible`,
  `err`, and `info` (fit diagnostics; arm b adds the screening fit and the
  second-stage design, arm c the provisional optima and the intermediate fits).
  `mc_results.csv` holds one row per repetition and arm.
- `mc_summary.json`: per arm, mean and median regret (with bootstrap confidence
  intervals), 90th percentile, maximum, median true M_frac, share of
  repetitions meeting the specification, crossing margins, lack-of-fit test,
  number of fits that did not converge; ratios of medians.
- `physics.json`: `trajectories[]` (time, temperature, supersaturation, M_frac
  for 60, 180 and 300 min of cooling); `loading[]` (share of the nuclei formed
  by primary nucleation against the seed loading); the true optimum and its
  KKT multiplier.
- `boundary.json`: `tgrid`, `true` (M_frac on the true process), and
  `models[name]` (design, fitted parameters, recommended cooling time, M_frac
  curve) for the three fixed reference designs.
- `landscape.json`: `rows[]`, one per grid cell (`C`, `rt`), with `neg_logdet`,
  `var_only`, fitted parameters, `tc`, `R_inf` and fit diagnostics; `summary`
  (best cell of each criterion); `operating`.
- `anchor_stats.json`: condition number and least determined direction of the
  Fisher information after screening, and the related numbers quoted in the
  text.
- `rate_ws.json`, `rate.json`: the constant K of Eq. (24) by formula
  (`K_formula`) and by direct Monte Carlo (`K_direct`, `K_direct_se`), the bias
  floor `R_inf`, and the Monte Carlo regrets `mc[n]` at every n.

Loading results for your own plots:

    import json, numpy as np
    d = json.load(open('CS3/data/mc_results.json'))
    R = np.array([r['regret'] for r in d['res']['c_sequential_decopt']])

or `pandas.read_csv('CS3/data/mc_results.csv')`.

## Reproducibility

- All random numbers come from seeded generators, with one independent stream
  per data set: CS1 uses `default_rng([seed, design])` for the data set of
  Table 2 and `default_rng([seed, n, design])` for the Monte Carlo check; CS2 uses `default_rng([seed, repetition, k])` (k = 0 screening
  data shared by arms b and c, k = 1..4 the arms), CS3 uses
  `default_rng([2000 + repetition, arm index])`. A repetition therefore gives
  the same data regardless of how many repetitions are run, in which order, or
  on how many workers.
- On one machine, repeated runs give identical results.
- Between machines or library versions, results that pass through nonlinear
  least-squares fits and ODE integration can differ in the last digits. For a
  few poorly determined fits far from the operating region (some cells of the
  design-space map of CS3), the difference can be larger, because the fit has
  several nearly equivalent solutions. The conclusions do not depend on these
  cells.
- `meta.code_hash` in every result file identifies the code version that
  produced it.

## Numerical settings

Decision regrets are small differences, and two of the three models are fitted
by nonlinear least squares, so the numerical settings matter. What was done:

- **CS1** uses closed-form expressions throughout (optimal batch time,
  curvature, coupling, sensitivities), so no finite-difference step enters the
  results. `self_checks` verifies each expression numerically, and the fit uses
  an analytical Jacobian and several starting points.
- **CS2** is also in closed form at the model level; the derivatives for the
  Fisher information and for G_dec are central differences of smooth analytical
  functions.
- **CS3** integrates an ODE system. Its results pass through fits of a poorly
  determined model, where a small integration error can move the fitted
  nucleation parameters and the recommended cooling time. The solver tolerances
  are therefore tight (`ODE_RTOL = 1e-10`, `ODE_ATOL = 1e-13` in
  `CS3/cs3/physics.py`), chosen from a convergence study that is tabulated next
  to the constants: at these values all reported numbers are converged to the
  digits shown, whereas at a relative tolerance of 1e-6 the bias floors change
  in the third digit and single cells of the design-space map by more than 10%.
  The finite-difference step of the fits (1e-5, relative) is five orders above
  the integration error. Every fit stores its convergence diagnostics, and
  `tables.py` reports the number of fits that did not converge.
- The tolerances used are recorded in the `meta` block of every CS3 result
  file.

## Adapting the code to another process

The method needs three ingredients, and the code is organized around them:

1. a model that predicts the measurements for given parameters (`conc` in
   CS1, `model_traj` in CS2, `measurement(..., 'model', theta)` in CS3);
2. the decision the model is used for, as a function that returns the
   model-based optimal operating point (`tau_opt` in CS1, `find_model_opt` in
   CS2, `tc_star` in CS3);
3. the Fisher information of a candidate experiment (`fisher_point` in CS1,
   `fisher_T` in CS2, `condition_fim` in CS3), which only needs the model
   sensitivities and the measurement noise.

The design criteria (`phi_dec` in CS1; `extended_criterion` in CS2; the bias
floor `R_inf_full` and the constant `K_formula` in CS3) are built from these.
For a model that is only available as a simulation, `decision_information_resolve`
in CS1 shows how to obtain G_dec without any analytical derivative
(Eqs. 9 to 11), including the choice of the step sizes.

## Use of AI assistance

As stated in the manuscript, an AI assistant (Claude, Anthropic) was used to
write parts of the simulation and plotting code and its documentation. The
authors defined the problem, the criteria and the case studies, and reviewed,
tested and ran all code.

## License and citation

The code is released under the MIT License (see `LICENSE`). If you use it,
please cite the manuscript and this archive; `CITATION.cff` has the details.

Contact: Botond Szilágyi, szilagyi.botond@vbk.bme.hu
