# MatDCC

Reproducibility package for **MatDCC: Deficit-Aware Candidate-Space Construction
for Federated Learning over Heterogeneous Materials Data**.

MatDCC constructs a candidate pool each round using material profiles and coverage
deficits. A selector then chooses the clients that participate in training.
This release covers the Dataset A experiments. See [the validation record](VALIDATION.md)
for measured results and [the Chinese guide](运行说明.md) for run instructions.

## Standalone paper implementation

Start with **[matdcc.py](matdcc.py)** to read the algorithm. This single file
implements Sections 2.1--2.3 using NumPy only, without importing the archived
experiment engines. Run a synthetic 40-client demonstration with:

```bash
python matdcc.py
```

It prints the 15-client candidate pool, its construction trace, and the five
clients sampled for training. No dataset or GPU is needed for this demo.
See [the algorithm guide](docs/algorithm.md) for inputs, equation mapping,
state updates and validation scope. `run_experiment.py` continues to use the
archived engines for historical experiment reproduction; the standalone file
is an additional paper implementation, not a replacement training pipeline.

## What is included

- Dataset A main comparisons and mechanism ablations (`main`).
- External candidate-pool controls (`external`).
- Oort and FedPPO selector extensions (`oort`, `fedppo`).
- A separate supplementary overhead benchmark.
- Same-seed historical main-result reference and basic consistency tests.

The release excludes Dataset B and the long-paper-only Full, Coarse, clean
and sensitivity experiments.

The four archived engines deliberately remain separate to preserve experiment
variants. Internal `stage1_notarget_random` means the submitted MatDCC default.
Do not run the engines' legacy command-line defaults directly: these defaults
do not reproduce the archived configurations. Use `run_experiment.py`.

## Environment and data

In a Python environment with the appropriate PyTorch CPU or CUDA build, run
`python -m pip install -r requirements.txt`. The versions used for the reported
validation are listed in `requirements-tested.txt`.

Supply the processed Dataset A parquet directory with `--data-dir`. The historical
snapshot contains 93,902 records in five chunks; the experiment takes 90,000.
The source conversion metadata identifies the target as `formation_energy_peratom`,
stored locally as `primary_target_value`. The features are 97 element indicators,
9 lattice entries and 2 numeric descriptors. Inspect `build_raw_features` in the
engine for the exact column fallback contract. Data conversion/download is not
included: an arbitrary current upstream snapshot need not reproduce this split.
The processed snapshot is supplied separately by the experimenter.

## First local check (one seed)

Run commands from this directory. Replace `PATH_TO_PARQUET` with your actual path.

```powershell
python -m unittest discover -s tests -v
python run_experiment.py --suite main --seed 13579 --methods random matdcc static --data-dir "PATH_TO_PARQUET" --output-dir outputs/check_13579
python scripts/compare_reference.py --results outputs/check_13579
```

This is a full-size, 50-round check of three representative methods, not all
methods or all eight seeds. `--smoke` instead uses 4,000 samples and 3 rounds;
never cite smoke metrics as paper results. Output directories must be new.
`--device cpu` is supported but is not the default CUDA execution environment.

The comparison prints actual same-seed deviations. Absolute tolerances of 0.02
for R2 and MAE are diagnostic thresholds fixed before the run, not significance
tests or proof of equivalence. Do not tune parameters/seeds to pass the check.

## Full experiment entry points

```powershell
python run_experiment.py --suite main --seed 13579 --data-dir "PATH_TO_PARQUET" --output-dir outputs/main_13579
python run_experiment.py --suite external --seed 13579 --data-dir "PATH_TO_PARQUET" --output-dir outputs/external_13579
python run_experiment.py --suite oort --seed 13579 --data-dir "PATH_TO_PARQUET" --output-dir outputs/oort_13579
python run_experiment.py --suite fedppo --seed 13579 --data-dir "PATH_TO_PARQUET" --output-dir outputs/fedppo_13579
```

The archived main/external seeds are 13579 24680 31415 27182 16180 11235 42424 98765.
The extensions use 13579 24680 31415. Pass multiple integers after `--seed` for
multi-seed runs. Preserve the separate extension protocols; do not pool them
with the eight-seed main results.

## Timing experiment (separate from accuracy reproduction)

```powershell
python scripts/benchmark_overhead.py --data-dir "PATH_TO_PARQUET" --seeds 13579 --repeats 2 --output-dir outputs/cost_13579
```

This removes unnecessary profiling from Random-K and excludes test diagnostics,
FedPPO-only validation proxies and logging from core time. CUDA is synchronized;
the first three rounds are excluded from timing aggregates. It checks identical
NT pool membership and scores against the archived path at rounds 1,25,50.
Removal of unused DataLoaders may change RNG consumption, so its accuracy
metrics are NOT replacements for the original main experiments.
Communication output is a full-FP32 unicast payload estimate, not network measurement.

## Results and interpretation

`summary_by_seed.csv` is the primary prediction output. The historical engine's
`summary_mean_std.csv` uses population SD; `paper_summary_sample_sd.csv` explicitly
provides sample SD for paper reporting. A single seed cannot estimate across-seed
uncertainty. `COMPLETE.txt` is written only after a successful requested run.

The simulator computes full profiles for baseline/audit purposes, but the NT
selector does not consume exact target-distribution summaries. Loss computation
still uses labels locally. This is not differential privacy or a deployed
distributed security boundary. Profiles may expose distributional information.
Do not interpret historical common-loop `round_seconds` as fair end-to-end
selection overhead: use the separate overhead benchmark.
