# From the manuscript to the code

Where each equation, algorithm step, figure and table of the manuscript is
implemented or produced. Numbers refer to the manuscript version of
26 November 2026. File names without a folder are the core modules:
`cs1/core.py` (in `CS1/`), `cs2/core.py` (in `CS2/`), and `physics.py`,
`measure.py`, `decision.py`, `regret.py`, `arms.py` (in `CS3/cs3/`).

## Equations

| Eq. | What it is | CS1 (Section 3.2) | CS2 (Section 3.3) | CS3 (Section 3.4) |
|---|---|---|---|---|
| (1) | model-based optimal decision u*(θ) | `tau_opt` (closed form), `tau_opt_numerical` | `argmax_generic`, `find_model_opt` | `decision.py: tc_star('model', theta)` |
| (2) | decision regret | `regret` | `regret_true` | `decision.py: regret` (constrained form, Eq. 21) |
| (3) | curvature H of the objective at the optimum | `curvature_H` | `compute_Gdec` | not used (optimum on a constraint) |
| (4) | decision-parameter coupling B | `coupling_B` | `compute_Gdec` | not used |
| (5) | sensitivity of the optimal decision, H⁻¹B | `decision_information_resolve` (`du_dtheta`) | implicit in G_dec | not used |
| (6) | decision information matrix G_dec = BᵀH⁻¹B | `decision_information` | `compute_Gdec` | replaced by c_dec, Eq. (22) |
| (7) | expected regret, correct model | `expected_regret`; Monte Carlo check `mc_regret` | special case of Eq. (15) | not used |
| (8) | decision A-optimal criterion Φ_dec | `phi_dec`; minimized in `design_search` | special case of `extended_criterion` | not used |
| (9) | G_dec from the decision sensitivity | `decision_information_resolve` | not used | not used |
| (10) | finite-difference stencil for H | `decision_information_resolve` (scalar form) | `compute_Gdec` | not used |
| (11) | decision sensitivity by re-solving | `decision_information_resolve` | not used | not used |
| (12) | pseudo-true parameter θ*(ξ) | | `pseudo_true` | `measure.py: pseudo_true_full` |
| (13) | score covariance Ω | | `sandwich_general` | `regret.py: sandwich` |
| (14) | bias floor R∞(ξ) | | `R_inf_of` | `regret.py: R_inf_full` |
| (15) | expected regret under structural error | | `extended_criterion`; `run_oracle.py: summarize_design` | constrained form: Eq. (25) |
| (16) | misspecification-aware design criterion | | `extended_criterion`, minimized in `run_oracle.py: main` (exhaustive) and `run_sequential.py: fixed_state`, `run_one_rep` (greedy) | bias term mapped in `make_landscape.py: cell`; placement rule in `arms.py: arm_c_sequential_decopt` |
| (17) | prior-averaged single-shot criterion | | not used in the case studies | not used |
| (18) | plug-in estimate of Ω | | `sandwich_general` called with the plug-in truth from `diagnose` (the mismatch is taken from the fitted mismatch class) | not used |
| (19) | constrained decision problem | | | `decision.py: tc_star` |
| (20) | exact-penalty loss | | | `decision.py: penalized_loss`, `LAMBDA_M` |
| (21) | regret of a recommendation, constrained case | | | `decision.py: regret` |
| (22) | constraint sensitivity c_dec | | | `regret.py: constraint_gradient` |
| (23) | piecewise-linear regret | | | not coded as a formula: `penalized_loss` evaluates the loss exactly |
| (24) | expected regret at an active constraint, K/√n | | | `regret.py: K_formula` (closed form), `leading_constant` (direct Monte Carlo) |
| (25) | upper bound R∞ + K/√n under structural error | | | `regret.py: R_inf_full`, `sandwich`, `K_formula`; drawn in `plots.py: rate` |
| (26) | concentrations of A and B | `conc` | `_ab` | |
| (27) | optimal batch time | `tau_opt` | | |
| (28) | true k₂(T) with the kinetic transition | | `k2_true` | |
| (29) | economic objective | | `J_true`, `J_model`, `J_pw` | |
| (30) | moment equations | | | `physics.py: _rhs_true`, `_rhs_model` |
| (31) | true growth and nucleation kinetics | | | `physics.py: _rhs_true` |
| (32) | model kinetics (no primary nucleation) | | | `physics.py: _rhs_model` |
| (33) | decision: shortest batch meeting the M_frac specification | | | `decision.py: tc_star`, `batch_time` |

Other quantities:

| Quantity | CS1 | CS2 | CS3 |
|---|---|---|---|
| parameter sensitivities | `sensitivities` (analytical) | `sens` | inside `measure.py: condition_fim` |
| Fisher information I(ξ, θ) | `fisher_point`, `fisher` | `fisher_T` | `measure.py: condition_fim`, `fisher` |
| D-optimal criterion log det I | `log_det`; maximized in `design_search` | `dopt_crit_factory` | `arms.py: d_optimal` |
| maximum likelihood fit | `fit` | `fit_smooth` | `measure.py: fit_full` |
| confidence intervals of the parameters | `conf_halfwidth` | `run_oracle.py: summarize_design` | |
| sandwich covariance I⁻¹ΩI⁻¹ (Section 2.5) | | `run_oracle.py: summarize_design` | `regret.py: sandwich` |
| KKT multiplier μ* (Section 2.7) | | | `decision.py: optimal_multiplier` |
| solubility c*(T) | | | `physics.py: cstar` |
| measurements and their noise | `simulate_means`, `sigma` | `simulate_data`, `sigma` | `measure.py: run_condition`, `noisy_data`, `SIG_C`, `SIG_D`, `SIG_M` |
| ODE solver tolerances | | | `physics.py: ODE_RTOL`, `ODE_ATOL` |

## Algorithm 1 (decision A-optimal design, correct model)

| Step | CS1 | CS2 |
|---|---|---|
| 1. decision problem, nominal parameters | `J`, `theta_true` | `J_model`, `theta_nom` |
| 2. nominal optimum | `tau_opt` | `find_model_opt` |
| 3. curvature H | `curvature_H` (closed form); by differences in `decision_information_resolve` | `compute_Gdec` |
| 4. decision sensitivity | `coupling_B` (B directly); by re-solving in `decision_information_resolve` | `compute_Gdec` (B directly) |
| 5. weight G_dec | `decision_information` | `compute_Gdec` |
| 6. design search | `design_search` (exhaustive) | `greedy_design`; exhaustive in `run_oracle.py: main` |
| 7. estimation and decision | `fit`, `tau_opt` (in `run_cs1.py`) | `fit_smooth`, `find_model_opt` |

## Algorithm 2 (sequential decision-oriented design)

| Step | CS2 | CS3 |
|---|---|---|
| 1. Screening (D-optimal) | `run_sequential.py: fixed_state` (`xi_screen`), `run_one_rep` | `arms.py: SCREEN` |
| 2. Diagnosis: fit, lack-of-fit test, mismatch class, conservative plug-in | `diagnose`, `profile_ttr`, `fit_pw_fixed_ttr` | screening fit and provisional optimum in `arms.py: arm_c_sequential_decopt`; lack-of-fit test in `tables.py: lack_of_fit` |
| 3. Decision-oriented design of the remaining conditions | `run_sequential.py: run_one_rep` (greedy loop over `extended_criterion`) | `arms.py: at_operating` with `LADDER_C1`, `LADDER_C2` (placement at the minimum of the bias map) |
| 4. Refit without the flagged screening data, decide | `flag_high_mismatch`; `run_sequential.py: run_one_rep` | `arms.py: arm_c_sequential_decopt` (screening data dropped as a whole) |

## Figures

| Figure | Content | Computed by | Data file | Drawn by → file in `figures/` |
|---|---|---|---|---|
| 1 | Yield of B over the experimental space, with both designs | `CS1/run_cs1.py` | `cs1.json` (`maps`, `designs`) | `plots_cs1.py: landscape` → `cs1_landscape` |
| 2 | Expected regret against n, correct model | `CS1/run_cs1.py` | `cs1.json` (`designs.*.mc`) | `plots_cs1.py: regret` → `cs1_regret` |
| 3 | Arrhenius plot of k₂ and the two fits | `CS2/run_oracle.py` | `cs2_oracle.json` (`arrhenius`) | `plots_cs2.py: oracle_figs` → `cs2_arrhenius` |
| 4 | True objective and recommended operating points | `CS2/run_oracle.py` | `cs2_oracle.json` (`landscape`) | `plots_cs2.py: oracle_figs` → `cs2_landscape` |
| 5 | Expected regret against n, true response known | `CS2/run_oracle.py` | `cs2_oracle.json` (`asymptotic`, `mc`) | `plots_cs2.py: oracle_figs` → `cs2_regret` |
| 6 | Realized regret of the four arms | `CS2/run_sequential.py` | `cs2_seq.json` | `plots_cs2.py: seq_figs` → `cs2_seq_regret` |
| 7 | Placement of the second-stage conditions | `CS2/run_sequential.py` | `cs2_seq.json` | `plots_cs2.py: seq_figs` → `cs2_seq_designs` |
| 8 | Recommended operating points of the four arms | `CS2/run_sequential.py` | `cs2_seq.json` | `plots_cs2.py: seq_figs` → `cs2_seq_optima` |
| 9 | Supersaturation profiles; primary share of the nuclei | `CS3/run_figdata.py: physics` | `physics.json` | `plots.py: physics` → `cs3_physics_a`, `cs3_physics_b` |
| 10 | D-optimal criterion and bias term over the design space | `CS3/make_landscape.py` | `landscape.json` | `plots.py: landscape` → `cs3_landscape_a`, `cs3_landscape_b` |
| 11 | Nucleated mass fraction against cooling time, true and fitted | `CS3/run_figdata.py: boundary` | `boundary.json` | `plots.py: boundary` → `cs3_boundary` |
| 12 | Regret against n, well-specified control | `CS3/run_figdata.py: rate_ws` | `rate_ws.json` | `plots.py: rate_ws` → `cs3_rate_ws` |
| 13 | Regret against n under structural error | `CS3/run_figdata.py: rate` | `rate.json` | `plots.py: rate` → `cs3_rate` |
| 14 | Regret and true M_frac of the four arms | `CS3/run_mc.py` | `mc_results.json` | `plots.py: arms` → `cs3_arms_a`, `cs3_arms_b` |

## Tables

| Table | Content | Source |
|---|---|---|
| 1 | Kinetic parameters and settings, reaction cases | constants at the top of `CS1/cs1/core.py` and `CS2/cs2/core.py`; true optima from `true_optimum` in each |
| 2 | Estimates, confidence intervals and criteria, correct model | `CS1/tables_cs1.py` → `tables/cs1_table2_rows.tex` |
| 3 | Designs with the true response known | `CS2/tables_cs2.py: oracle_tables` → `tables/cs2_oracle_rows.tex` |
| 4, upper part | Four arms, kinetic transition | `CS2/tables_cs2.py: seq_tables` → `tables/cs2_seq_rows.tex`, `data/cs2_seq_summary.json` |
| 4, lower part | Four arms, crystallization | `CS3/tables.py` → `tables/table_arms.tex`, `data/mc_summary.json` |
| 5 | True kinetics, process settings, measurements | constants in `CS3/cs3/physics.py`, `measure.py`, `decision.py`; `CS3/tables.py` → `tables/table_physics.tex` |

## Numbers quoted in the text

| Quantity | Where to find it |
|---|---|
| CS1: τ*, J*, H, B, diagonal of G_dec, the two designs, log det I, Φ_dec, their ratio | printed by `CS1/tables_cs1.py`; stored in `data/cs1.json` |
| CS1: agreement of the Monte Carlo estimates with Eq. (7) | `data/cs1.json` (`mc_worst_rel_dev`, `designs.*.mc[n].rel_dev`) |
| CS1: agreement of the closed forms with numerical evaluation | `data/cs1.json` (`checks`) |
| CS2: lack-of-fit statistic, profile-likelihood interval of T_tr, plug-in transition, flagged conditions, second-stage conditions above the transition | printed by `CS2/tables_cs2.py`; stored in `data/cs2_seq_summary.json` (`tail`) and per repetition in `data/cs2_seq.json` (`screen`) |
| CS2: ratios of medians between arms | `data/cs2_seq_summary.json` (`ratios`) |
| CS3: true optimum, KKT multiplier μ* | `data/physics.json` (`tc_true`, `mu_star`) |
| CS3: condition number after screening, nucleation share of the least determined direction, alignment of c_dec | `data/anchor_stats.json` |
| CS3: best cell of each criterion over the design space | `data/landscape.json` (`summary`) |
| CS3: bias floors of the fixed designs, K by formula and by Monte Carlo | `data/rate.json`, `data/rate_ws.json` |
| CS3: where the fitted models place the constraint boundary | `data/boundary.json` (`models[...].tc`, `bs`) |
| CS3: crossing counts and margins, lack-of-fit statistics, ratios of medians | printed by `CS3/tables.py`; stored in `data/mc_summary.json` |
| CS3: provisional optima of arm (c) after screening and after the first round | `data/mc_results.json` (`info.tc_provisional` of arm `c_sequential_decopt`) |
