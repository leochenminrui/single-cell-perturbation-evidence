# Analysis protocol

Recorded: 2026-09-29, 02:58 UTC (10:58 Asia/Shanghai). This protocol is recorded
before inspecting newly downloaded validation expression matrices or running the
new simulations/model comparisons. The existing RPE1 results have already been
examined and are development evidence. This is not a prospective registration.

## Estimands and decision

For fixed predictions p, observed target means y and weights, retain
s_i(U,V)=M(p_i-c_U,y-c_V), S_i=(AA_i+BB_i)/2, N_i=(AB_i+BA_i)/2 and
Delta=(N_1-N_0)-(S_1-S_0). Higher Pearson/cosine is better. Targets receive equal
weight in global summaries. Pair direction and model order are stored explicitly.
These are conditional scoring quantities. Ideal-reference quality is a separate
estimand available exactly in simulation only.

Primary statistic: Pearson across the fixed gene panel. Secondary: uncentred cosine.
Primary tolerance: 0.01 score units; sensitivity: 0 and 0.02. Reference budgets:
2, 4, 8, 16, 32 per technical stratum per reference, limited by disjoint sampling
feasibility. RPE1 historical reproduction additionally retains its original k=20.
Use the same targets at all feasible budgets and report any exclusions before scores.

Report empirical reference-randomization quantiles and Monte Carlo error separately.
For a global pair, a stable positive/negative comparison requires the same direction
beyond tolerance under both shared and nonshared construction in at least 95% of
reference draws, supported by a one-sided exact binomial lower bound. Use a 0.05
family error budget divided across examined global pairs and budgets. The draws are
independent randomizations conditional on a fixed finite pool; their confidence
bound concerns the randomization probability, not biological performance. A proposed
budget must meet this condition at that budget and every larger tested budget.
Otherwise report unresolved. Target-level quantile classes are descriptive, without
claims of simultaneous significance. Preserve cases with stable but incorrect ideal
rankings. No bias-corrected Pearson estimator is proposed without validation.

## Simulation

Development seed 20260929; confirmation seed 20261001, with independent realizations
and unobserved intermediate signal/correlation settings. Define true control and
perturbation profiles, prediction errors and ideal-reference scores explicitly.
Include common-response-only prediction, clearly separated and near-tied models,
and unequal dependence on control error. Vary signal strength, gene correlation,
reference budget and finite-pool fraction. Compare shared, disjoint nonshared and
ideal references. Record wrong-direction rates, resolved fractions, unresolved
near-ties, ideal-score interval coverage (diagnostic, not promised) and held-out-draw
stability calibration. Report every configured cell and failure, including negative
results. Do not tune on confirmation results; any amendment is separately dated.

## External data and models

Primary candidate sources are Norman 2019 combinatorial CRISPRa and Tian 2021
neuronal CRISPRa from the cited scPerturb archive. These are independent experimental
sources from the RPE1 development data and from each other. Raw-file identity and
metadata are checked before defining eligible targets. If metadata/coverage makes a
candidate unsuitable, record the reason and choose an explicitly documented source
replacement before scoring. Never merge them into the frozen review denominator.

Prefer recoverable published predictions with complete input/split/gene identity.
If unavailable, train affordable models with distinct inductive biases: regularized
linear prediction, nearest-neighbour prediction, and a nonlinear multilayer predictor,
alongside training-control and training-perturbation means. Report them as newly fitted
lightweight models, not reproduced GEARS/scGPT checkpoints or a comprehensive model
benchmark. Features must derive from training expression and declared perturbation
identity; no test expression informs fitting, model selection or gene selection.

Use perturbation-level holdouts. For combinatorial data, test novel combinations of
constituents present in training. For single-gene data, use held-out targets with
training-derived gene features; record any gene-identity failures. Fix train/validation/
test assignment by seeded identity hashing before model fitting. Select hyperparameters
on training/validation only; use one declared fit per model for the primary comparison.
Control cells are split into training, scoring and held-out large-reference subsets;
the latter is an imperfect sensitivity reference and never labelled biological truth.
Preserve technical strata when sufficiently populated and report eligibility losses.

Use 200 jointly sampled reference draws, coupled across budgets and shared across
models and targets. Store all four score cells, actual reference identities, gene
order, transformations and fixed predictions. Check 1,000- and 2,000-gene training-
selected panels where feasible. Assess target-identity retrieval and a permutation
negative control; mean predictors must not be credited with target-specific learning.
Report global and target-level behavior even if model rankings never reverse.

## Evidence repair and reporting

Reconstruct only what extant screening/extraction records support. Mark original,
reconstructed and missing evidence separately. Distinguish explicit absence from
unreported information and inaccessible sources. Recompute the full-text-supported
subset and keep the original frozen values alongside any justified corrections.
Do not claim independent human screening or historical dates that are not recorded.

Keep prior results and negative cases. Amend this protocol before dependent execution
if feasibility requires a change. Finish the manuscript around verified results,
with source locators and implementation details in supplementary/reproduction files.
