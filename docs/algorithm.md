# Standalone MatDCC

`matdcc.py` contains the algorithm itself, with only NumPy as a dependency.
The public name MatDCC corresponds to the no-target default in the submitted
paper. There is no Full/Coarse mode and no target-distribution input.

## Paper-to-code mapping

| Paper | Implementation |
|---|---|
| Section 2.1: fixed material-profile quantile bins and utility | `MatDCC.__init__`, `quantile_bins`, `normalize` |
| Eq. (1): risk, under-selection and anchor score | `build_pool`, `pool_from_scores` |
| Section 2.2: top-utility retention | first slots in `pool_from_scores` |
| Eq. (2): largest relative-deficit bin | quota/count loop in `pool_from_scores` |
| Eq. (3): coverage gain and representative selection | `gain` and candidate tie-breaking |
| Section 2.3: uniform readout | `sample` |
| Eq. (4): participation and gain-history updates | `update` |

Default coefficients are those reported in Section 3.1: M=15, K=5,
rho=0.45, three bins, utility weights (0.20,0.30,0.35,0.15), risk weights
(0.35,0.25,0.20,0.20), anchor weights (0.55,0.35,0.10), lambda_c=0.02,
lambda_g=0.05 and beta=0.8.

## Inputs and lifecycle

Pass an N-by-4 matrix, one row per client, in this order:

1. Training sample count.
2. Fraction of samples containing rare elements (identified from aggregated
   training statistics).
3. Normalized material-cluster entropy.
4. Mean absolute magnitude of local structural descriptor means and variances.

All inputs must be finite. Client identifiers default to 0 through N-1;
custom unique integer identifiers are supported. This implementation assumes a
fixed available client roster and fixed material summaries across rounds.
Re-initialize deliberately if the roster changes; it does not implement churn.

```python
import numpy as np
from matdcc import MatDCC

rng = np.random.default_rng(13579)
# Synthetic summaries only: replace with locally computed material summaries.
selector = MatDCC(rng.random((40, 4)))
for round_index in range(1, 4):
    loss_std = rng.random(40)   # replace with current per-client loss deviations
    missing_rate = np.zeros(40)
    pool = selector.build_pool(loss_std, missing_rate, round_index)
    selected = selector.sample(pool, rng)
    # Train selected clients, aggregate, and evaluate validation utility here.
    # These synthetic values only illustrate the API:
    selector.update(selected, update_norms=np.ones(5), validation_gain=0.01)
```

Call `update` exactly once after each round, including if a different downstream
selector picks the K clients. Pool membership alone does not change history.
Supply update norms aligned with the selected IDs. The validation gain is
current minus previous validation utility; in the paper this is validation R2.
Loss standard deviations are refreshed for all available clients each round.
The module performs neither local training nor FedAvg nor data preprocessing.
Loss evaluation still uses labels locally; this is not a differential-privacy
implementation.

`pool_from_scores` accepts already computed risk and under-selection vectors,
for integration with existing profile producers. It returns the same result
structure as `build_pool`, including the ordered IDs and construction trace.

## Numerical conventions

- Nonfinite summaries are rejected, rather than silently imputed.
- Constant dimensions are omitted from coverage; repeated quantiles collapse.
- Min-max normalization uses a 1e-12 denominator stabilizer as in the archive.
- Utility slot count uses Python `round` (ties to even).
- Backbone utility ties, unspecified in the paper, use the archived NumPy/
  pandas quicksort ordering. Coverage ties follow the paper's rotating dimension
  priority, then score, utility, risk-bin score and client identifier.
- Round numbers start at one; history refers to completed prior rounds.

## Verification (2026-12-04)

- Five repository tests pass, including 40 pool comparisons against the archived
  NT implementation (10 synthetic profile tables, rounds 1, 2, 25 and 50).
- Those comparisons verify ordered candidate IDs, anchor scores and equal-seed
  uniform readout. Tests also cover constant bins, invalid inputs and selected-only
  history updates.
- A local replay of the saved full-size seed-13579 MatDCC run verified identical
  ordered candidate pools in all 50 rounds, using its saved risk/history profiles.
  The large local profile logs are not distributed in this repository.

This validates pool construction on these inputs. It is not a new end-to-end
training run through the standalone module. The archived experiment entry points
remain unchanged, and their prior validation is described in `VALIDATION.md`.
