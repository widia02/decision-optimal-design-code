# The statistics in plain language

This note explains the statistical ideas used in the code for readers with a
chemical engineering background. Each entry says what the term means, why it is
needed here, and where it appears in the code. Equation numbers refer to the
manuscript.

Notation used throughout:

| Symbol | Meaning | In the code |
|---|---|---|
| θ | model parameters (kinetic constants) | `theta` |
| ξ | experiment design: the list of experimental conditions | `design` (CS1, CS3), `temps` (CS2) |
| u | decision: the operating conditions chosen with the model | `tau` (CS1), `u` (CS2), `tc` (CS3) |
| J | process objective to be maximized (CS2) | `J_true`, `J_model` |
| n | number of replicate batches per condition | `n` (CS1), `n_rep` (CS2), `NREP` (CS3) |
| σ | standard deviation of the measurement noise | `sigma` (CS2), `SIG_C`, `SIG_D`, `SIG_M` (CS3) |

---

## 1. The workflow that is being judged

1. **Design**: choose the experimental conditions ξ.
2. **Experiment**: run them (here: simulate them on a "true" process and add
   measurement noise).
3. **Fit**: estimate the parameters, giving θ̂ ("theta hat").
4. **Decide**: compute the operating point that is optimal *according to the
   fitted model*, u*(θ̂) (Eq. 1).
5. **Score**: apply that operating point to the *true* process and see how much
   performance was lost.

Classical experiment design judges step 3 (how precise are the parameters?).
This work judges step 5.

## 2. Regret

The **regret** is the performance lost by operating at the model-based optimum
instead of the true optimum (Eq. 2):

    regret = (true performance at the true optimum) - (true performance at the recommended point)

It is zero for a perfect recommendation and never negative. It has the units of
the objective: dimensionless profit in CS2, minutes of batch time in CS3.
Because the true process is known in a simulation study, the regret can be
computed exactly.

Code: `regret` (CS1), `regret_true` (CS2), `regret` in `cs3/decision.py` (CS3).

## 3. Maximum likelihood and least squares

The **maximum likelihood estimate** is the parameter vector under which the
observed data are most probable. If the measurement errors are independent and
Gaussian with known standard deviations, this is the same as **weighted least
squares**: minimize the sum of squared residuals, each divided by its noise
standard deviation. Nothing more exotic than a least-squares fit is used
anywhere in the code.

Only the *mean* of the n replicates at each condition is needed for the fit, and
the mean of n measurements has the noise σ/√n. The code therefore simulates the
replicate means directly.

Code: `fit` (CS1), `fit_smooth` (CS2), `fit_full` (CS3).

## 4. Sensitivities and the Fisher information

The **sensitivity** of a measurement is its derivative with respect to a
parameter: how much the predicted value changes when the parameter changes. An
experiment can only inform about a parameter if its measurements are sensitive
to it.

The **Fisher information matrix** I(ξ, θ) collects this for a whole design. For
Gaussian noise,

    I = sum over all measurements of (sensitivity vector)(sensitivity vector)^T / σ²

Three facts are used again and again:

- Information is **additive**: the information of a design is the sum of the
  contributions of its conditions.
- Its **inverse is the covariance** of the parameter estimates: with n
  replicates, cov(θ̂) ≈ I⁻¹/n. Large information means small uncertainty.
- Its **eigenvectors** are the parameter combinations the data determine
  independently. A small eigenvalue marks a poorly determined combination.

Code: `sensitivities`, `fisher_point` (CS1); `sens`, `fisher_T` (CS2);
`condition_fim`, `fisher` (CS3).

## 5. Classical design criteria

A design criterion condenses the information matrix into one number to be
optimized.

- **D-optimality** maximizes det I, equivalently log det I. Geometrically, it
  minimizes the volume of the confidence region of the parameters. It treats all
  parameter directions alike.
- **A-optimality** minimizes trace(I⁻¹), the sum of the parameter variances.
- **L-optimality** minimizes trace(I⁻¹ W) with a weight matrix W; **c-optimality**
  is the special case of a single weighted direction, cᵀ I⁻¹ c.

Code: `log_det`, `phi_dec` (CS1); `dopt_crit_factory` (CS2); `d_optimal` (CS3).

## 6. The decision information matrix G_dec and the decision criterion

Not every parameter error matters for the decision. Two things determine how
much an error costs:

- how far it **moves the optimum**: the coupling matrix B (Eq. 4) and the
  sensitivity of the optimal decision, ∂u*/∂θ = H⁻¹B (Eq. 5);
- how much a displaced decision **costs**: the curvature H of the objective at
  the optimum (Eq. 3). A flat optimum forgives.

Together they give the **decision information matrix** G_dec = Bᵀ H⁻¹ B (Eq. 6).
The expected regret is, to leading order (Eq. 7),

    E[regret] ≈ trace( I⁻¹ G_dec ) / (2n)

Minimizing it is the decision-oriented design criterion (Eq. 8). It is an
L-optimality criterion whose weight matrix is not chosen by the analyst but
follows from the decision problem.

Code: `decision_information` (CS1, closed form), `decision_information_resolve`
(CS1, without analytical derivatives), `compute_Gdec` (CS2).

## 7. Locally optimal design and nominal parameters

All these criteria depend on θ, which is unknown before the experiments. The
standard remedy is to evaluate them at a best guess, the **nominal** parameters
(`theta_nom`, `THETA_NOM`). Such designs are called *locally optimal*. In a
sequential workflow the guess is replaced by the fit to the first experiments.

## 8. A structurally wrong model: pseudo-true parameters

A model is **misspecified** (structurally wrong) if no parameter values make it
reproduce the true process: a mechanism is missing, or a rate law has the wrong
form. Such a model has no "true parameters". With more and more data, its fit
converges instead to the **pseudo-true parameters** θ*: the values that fit the
true response best *at the design points* (Eq. 12).

The crucial consequence: θ* **depends on the design**. Experiments placed where
the model is badly wrong drag the parameters toward compensating for the error
there, and the model then extrapolates poorly to the operating point.

In the code, θ* is obtained by fitting the model to the *noise-free* true
response at the design points.

Code: `pseudo_true` (CS2), `pseudo_true_full` (CS3).

## 9. Bias floor R∞

The **bias floor** R∞(ξ) is the regret that remains with infinite data (Eq. 14):
the regret of the decision recommended by the model with the pseudo-true
parameters. It comes from the model structure, not from noise, so replication
does not reduce it. It is the central quantity of both case studies: the
D-optimal designs have a large R∞, the decision-oriented ones a small one.

Code: `R_inf_of` (CS2), `R_inf_full` (CS3).

## 10. Sandwich covariance

For a correct model, cov(θ̂) ≈ I⁻¹/n. For a misspecified model the scatter of
the estimates around θ* is larger and takes the **sandwich** form

    cov(θ̂) ≈ I⁻¹ Ω I⁻¹ / n

where Ω (Eq. 13) is like the Fisher information, except that each measurement
is weighted by (mismatch² + σ²)/σ² instead of 1. Without mismatch Ω = I and the
classical result returns. Measurements taken where the model is wrong inflate
the uncertainty. (The name describes the formula: Ω sits between two factors
I⁻¹.)

Code: `sandwich_general` (CS2), `sandwich` (CS3).

## 11. The extended criterion

Under structural error the expected regret has two parts (Eq. 15):

    E[regret] ≈ R∞(ξ) + trace( I⁻¹ Ω I⁻¹ G_dec ) / (2n)
                bias     variance

The decision-oriented design minimizes their sum (Eq. 16). Experiments placed
where the model is wrong pay twice: they raise the bias and they inflate the
variance.

Code: `extended_criterion` (CS2).

## 12. Where the mismatch information comes from: mismatch class and plug-in truth

R∞ and Ω require the true response, which nobody has. The practical route of the
manuscript (Section 2.6, Algorithm 2):

1. **Screening.** Spend part of the budget on a D-optimal design that spans the
   experimental space. A smooth model cannot fit data from both sides of a
   structural change, so the mismatch shows up as lack of fit.
2. **Diagnosis.** Fit a richer family of candidate truths, the **mismatch
   class** (in CS2: an Arrhenius law whose activation energy may change at an
   unknown temperature). The fitted member is the **plug-in truth**: it stands
   in for the unknown truth when R∞ and Ω are evaluated.
3. **Decision-oriented design** of the remaining experiments with the plug-in
   quantities.
4. **Refit and decide**, leaving out the screening data from the region flagged
   as mismatched, because they would bring the bias back.

Code: `diagnose`, `flag_high_mismatch` (CS2); `run_one_rep` in
`CS2/run_sequential.py`; `arm_c_sequential_decopt` (CS3).

## 13. Lack-of-fit tests

A lack-of-fit test asks whether the residuals of a fitted model are larger than
the measurement noise alone can explain.

- **Chi-square test with known noise** (CS3). For a correct model, the sum of
  squared residuals divided by the noise variance follows a chi-square
  distribution whose mean equals the number of degrees of freedom (number of
  measurements minus number of fitted parameters). A statistic far above this
  rejects the model. Code: `lack_of_fit` in `CS3/tables.py`.
- **Likelihood-ratio test** (CS2). Two models are compared, a simple one and a
  richer one that contains it. The improvement of the fit, n·(SSR_simple −
  SSR_rich)/σ², is compared with a chi-square distribution whose degrees of
  freedom equal the number of extra parameters. Code: `diagnose`.

An important limit, shown in CS3: such a test says *that* a model is wrong. It
does not say whether the error matters for the decision.

## 14. Profile likelihood and its confidence interval

To see how well the data determine one parameter, fix it at a trial value,
re-fit all other parameters, and record the quality of the fit. Repeating this
over a range of trial values gives the **profile likelihood**. All trial values
at which the fit is nearly as good as the best one (within a chi-square
threshold, 3.84 for 95%) form the confidence interval.

A *flat* profile means the data cannot determine the parameter. In CS2 the
screening data detect the kinetic transition but cannot locate it: the profile
of the transition temperature is flat over more than 30 °C. Any single value inside
the interval would be arbitrary, so Algorithm 2 takes the **conservative end**
of the interval, the one that attributes more of the experimental range to the
mismatch.

Code: `profile_ttr` (CS2).

## 15. An optimum on a constraint: KKT multiplier and exact penalty

In CS3 the optimum is not a stationary point but lies on a quality constraint
(the fastest cooling that still meets the fines specification).

- The **KKT multiplier** μ* is the price of the constraint: how much the
  objective would improve per unit of relaxation of the specification. Code:
  `optimal_multiplier`.
- A recommendation can violate the specification on the true process, so the
  loss must price violation. The **exact-penalty loss** (Eq. 20) adds λ times
  the violation to the batch time. If λ > μ*, minimizing this loss gives exactly
  the constrained optimum. Code: `penalized_loss`.
- At such an optimum the loss has a kink: erring to the safe side wastes time,
  erring to the other side violates the specification, and both cost in
  proportion to the error (Eq. 23). The regret is therefore first order in the
  estimation error and decays as 1/√n (Eq. 24), more slowly than the 1/n of an
  interior optimum. Code: `K_formula`, `leading_constant` in `cs3/regret.py`.

## 16. "Asymptotic" results and how they are checked

The regret expressions are **asymptotic**: they are leading terms that become
exact as the number of replicates grows. Two kinds of Monte Carlo simulation
check them (Section 3.1):

- **Checks of the expansion.** The parameter estimate is drawn from its
  theoretical normal distribution, the decision is recomputed and its regret
  evaluated exactly. This tests the step from parameter error to regret.
  Code: `mc_regret` (CS1); `mc_samples` in `CS2/run_oracle.py`;
  `mc_regret_samples`, `mc_regret_ws_samples` in `cs3/regret.py`.
- **Full-pipeline simulations.** Noisy data are simulated, the model is really
  fitted, designs are really adapted, and the final decision is scored. Nothing
  is assumed about the estimator. Code: `CS2/run_sequential.py`,
  `CS3/run_mc.py`.

## 17. Summaries of the Monte Carlo results

- **Median, mean, 90th percentile.** Regret distributions are skewed (many
  small values, a few large ones), so the median is the main summary; the mean
  and the 90th percentile describe the tail.
- **Bootstrap confidence interval.** To judge how precisely a median is known
  from a finite number of repetitions, the repetitions are resampled with
  replacement many times and the median is recomputed each time. The central
  95% of these medians is the confidence interval. Code: `boot_ci`.
- **Standard error** of a Monte Carlo mean: standard deviation of the samples
  divided by the square root of their number.
