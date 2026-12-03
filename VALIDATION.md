# Local validation — 2026-12-03

Validation used the authors' existing `oort` environment and processed Dataset A.
Dependency versions are recorded in `requirements-tested.txt`.

## Full-size, single-seed accuracy check

Seed **13579**, 90,000 samples, 40 clients, 50 rounds per method, CUDA,
one CPU thread. All three runs completed successfully.

| Method | Final test R2 | Final test MAE | Absolute difference from historical same-seed R2 / MAE |
|---|---:|---:|---:|
| Random-K | 0.8367139101028442 | 0.2938425838947296 | 0 / 0 |
| MatDCC | 0.8517049551010132 | 0.2614129483699798 | 0 / 0 |
| StaticPool | 0.8462421894073486 | 0.2746112942695617 | 0 / 0 |

The final R2 and MAE values match the archived CSV values exactly at the precision
read by the comparison script. This validates these three methods at this seed;
it does not establish an exact historical script identity or validate all seeds.

## Additional execution checks

The following runs completed at seed 13579 with 4,000 samples and 3 rounds:

- Main: Oort, FedPPO-Reg, stratified readout, Utility-only, Coverage-only,
  Risk-free, and DimShuffle.
- External: facility-location, clustered, and Oort candidate pools.
- Oort extension: both methods.
- FedPPO extension: both methods.

The overhead script completed with 4,000 samples, 4 rounds, one warm-up round,
and one repetition for Random-K and MatDCC. These small-data timings and smoke
accuracy values are execution checks only, not paper measurements.

Two consistency tests passed: archived configuration loading across all four
engines, and NT pool invariance to synthetic changes in target-summary/audit
fields. Python compilation also passed.

## Remaining scope

Full-size reruns of the other methods and multi-seed reproduction have not been
performed in this release check. Dataset B is not included. Raw local validation
outputs are stored separately from the publication directory.
