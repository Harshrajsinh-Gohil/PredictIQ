# ADR 0002: Reliability gate against a baseline and a single test evaluation

- Status: Accepted
- Date: 2026-12-22

## Context

AutoML tools often present the best of many candidates as a success. On small
or noisy datasets this can be worse than a simple baseline, yet look good.
The blueprint requires an honest "no reliable improvement over baseline"
state and a test set that is touched exactly once, after selection.

## Decision

- Every job trains Dummy baseline candidates (most frequent / mean and, where
  applicable, stratified) on the same split.
- Candidates are ranked on the validation split. The primary metric is
  accuracy for binary classification when every class has at least 10% of
  rows, F1-macro for imbalanced or multiclass classification, and R2 for
  regression (MAE and RMSE are reported alongside).
- A model is recommended only when all three hold:
  1. validation improvement over the best baseline is above the margin
     (0.01 for classification, 0.02 for regression);
  2. the lower bound of the 95% paired bootstrap confidence interval of the
     improvement is above zero;
  3. the cross-validation mean also beats the baseline cross-validation mean.
- If any condition fails, the job succeeds with `outcome = no_reliable_model`,
  keeps candidate comparison data and creates no model.
- When a model is created, the final estimator is the selected pipeline
  fitted on the training split. Classification calibration and regression
  conformal residual quantiles are fitted on the validation split. The final
  estimator is evaluated once on the held-out test split.
- Sufficiency refusals (single class, too few rows, unusable target) are hard
  errors and are checked before warning acknowledgements.

## Consequences

- The app sometimes reports "no reliable model". This is intended and shown
  as a valid result.
- Extra time is spent on bootstrap and cross-validation. Presets bound the
  search budget.
- Users see validation and test metrics separately with confidence intervals.

## Alternatives considered

- Select the best candidate on test: rejected, leaks test information.
- Create a model whenever it beats the baseline on validation by any margin:
  rejected, too easy to pass by chance on small data.
