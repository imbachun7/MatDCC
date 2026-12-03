"""Supplementary MatDCC/Random-K serial-simulator cost decomposition.

Imports the archived NT selector unchanged. Does NOT replace historical results.
No network is measured: communication.csv is an explicit FP32 unicast model.
Run in the oort environment. Output directories must be new.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'src/main_engine.py'
CONFIG = ROOT / 'configs/main.json'
DEFAULT_DATA = ROOT / 'data/jarvis'
NT = 'stage1_notarget_random'


def load_source(path):
    spec = importlib.util.spec_from_file_location('archived_matdcc', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def timed(device, fn):
    synchronize(device)
    start = time.perf_counter()
    value = fn()
    synchronize(device)
    return value, time.perf_counter() - start


def static_nt(src, data, cfg):
    """Only feature-derived summaries: no target statistics or stress labels."""
    rows = []
    for cid, idx in enumerate(data.client_indices):
        structure = data.X_train[idx, cfg.element_dim:]
        counts = np.bincount(data.train_material_clusters[idx],
                             minlength=data.material_cluster_count).astype(float)
        row = dict(client_id=cid, sample_size=len(idx),
                   rare_element_ratio=float(data.train_groups['rare_element'][idx].mean()),
                   material_cluster_entropy=src.entropy_from_counts(counts) /
                   max(1e-12, math.log(max(2, data.material_cluster_count))))
        for j, (mu, var) in enumerate(zip(structure.mean(0), structure.var(0))):
            row[f'structure_mean_{j}'] = float(mu)
            row[f'structure_var_{j}'] = float(var)
        rows.append(row)
    return pd.DataFrame(rows)


def loss_summaries(src, model, datasets, cfg, device):
    # Uses local labels to compute squared losses. Only scalar std is needed by NT.
    values = [src.evaluate_client_loss(model, ds, device, cfg.batch_size * 4)[:2]
              for ds in datasets]
    return np.asarray(values, dtype=np.float32)


def profiles_nt(src, static, losses, data, history, round_index):
    result = static.copy()
    risk = (0.35 * data.client_missing_rates.astype(np.float64)
            + 0.25 * src.minmax(losses[:, 1])
            + 0.20 * src.minmax(history.last_update_norm)
            + 0.20 * (1 - src.minmax(history.historical_gain_ema)))
    result['risk_score'] = src.minmax(risk)
    result['under_selected_score'] = 1 - src.minmax(
        history.selection_counts.astype(np.float64) / max(1, round_index))
    return result


def make_pool(src, profiles, cfg, rnd):
    return src.build_stage1_profile7_cover8_pool(
        profiles, cfg, rnd, np.random.default_rng(0),
        utility_fraction=cfg.stage1_utility_fraction,
        privacy_mode='no_target', coverage_policy='global_deficit')


def verify_nt(src, model, datasets, static_full, data, history, cfg, device, rnd, pool):
    """Untimed checks at rounds 1/25/50: same pool and scores as archived path."""
    legacy = src.compute_round_profiles(model, datasets, static_full, data,
                                       history, cfg, device, rnd - 1)
    expected = make_pool(src, legacy, cfg, rnd)
    assert pool.client_id.tolist() == expected.client_id.tolist(), 'NT pool mismatch'
    for key in ['stage1_profile_score', 'stage1_anchor_score', 'stage1_coverage_gain']:
        np.testing.assert_allclose(pool[key], expected[key], rtol=1e-6, atol=1e-7,
                                   equal_nan=True, err_msg=key)
    # Change target/stress audit fields without changing permitted risk input.
    altered = legacy.copy()
    for key in altered.columns:
        if key.startswith('target_') or key in ('is_stressed', 'material_value_score',
                                               'material_value_raw', 'combined_score'):
            altered[key] = np.arange(len(altered)) * 12345 + 999
    alternative = make_pool(src, altered, cfg, rnd)
    assert alternative.client_id.tolist() == expected.client_id.tolist()
    for key in ['stage1_profile_score', 'stage1_anchor_score']:
        np.testing.assert_allclose(alternative[key], expected[key], rtol=1e-6, atol=1e-7)


def run_method(src, data, static, static_full, cfg, seed, repeat, name, device, warmup):
    internal = NT if name == 'MatDCC' else 'random_k'
    src.set_seed(seed)
    offset = sum((i + 1) * ord(c) for i, c in enumerate(internal)) % 100000
    rng = np.random.default_rng(seed + offset)
    datasets = src.make_client_datasets(data)
    model = src.MaterialMLP(cfg.input_dim).to(device)
    history = src.init_history(cfg.num_clients)
    # Same initial utility and validation schedule for both methods.
    previous = src.evaluate_model(model, data.X_val, data.y_val, device, cfg.batch_size * 4)
    rows, checks, clients = [], [], []
    for rnd in range(1, cfg.rounds + 1):
        row = dict(method=name, seed=seed, repeat=repeat, round=rnd,
                   include_in_timing=rnd > warmup)
        if name == 'MatDCC':
            losses, row['client_forward_s'] = timed(device, lambda: loss_summaries(
                src, model, datasets, cfg, device))
            profiles, row['server_profile_s'] = timed(device, lambda: profiles_nt(
                src, static, losses, data, history, rnd - 1))
            pool, row['server_pool_s'] = timed(device, lambda: make_pool(src, profiles, cfg, rnd))
            ids = pool.client_id.to_numpy()
            if rnd in (1, 25, cfg.rounds):
                # Verification is excluded from all reported execution times.
                # Preserve RNG: even non-shuffled DataLoaders consume Torch RNG.
                with torch.random.fork_rng(devices=[device.index or 0] if device.type == 'cuda' else []):
                    verify_nt(src, model, datasets, static_full, data, history, cfg, device, rnd, pool)
                checks.append(dict(seed=seed, repeat=repeat, round=rnd,
                                   pool_and_scores_equal=True, target_audit_invariant=True))
        else:
            row.update(client_forward_s=0., server_profile_s=0., server_pool_s=0.)
            ids = np.arange(cfg.num_clients)
        selected, row['readout_s'] = timed(device, lambda: rng.choice(
            ids, cfg.K, replace=False).astype(int).tolist())
        clients.append(dict(method=name, seed=seed, repeat=repeat, round=rnd,
                            selected='|'.join(map(str, selected))))

        def train_selected():
            states, weights = [], []
            for cid in selected:
                state, info, _, _ = src.local_train(model, datasets[cid], cfg, device)
                states.append(state)
                weights.append(info['n_samples'])
                history.last_update_norm[cid] = info['update_norm']
            return states, weights

        (states, weights), row['local_training_s'] = timed(device, train_selected)
        _, row['aggregation_s'] = timed(device, lambda: src.fedavg_aggregate(
            model, states, weights, device))
        current, row['validation_s'] = timed(device, lambda: src.evaluate_model(
            model, data.X_val, data.y_val, device, cfg.batch_size * 4))

        def update_history():
            gain = src.safe_float(current['r2']) - src.safe_float(previous['r2'])
            for cid in selected:
                history.selection_counts[cid] += 1
                history.historical_gain_ema[cid] = .8 * history.historical_gain_ema[cid] + .2 * gain

        _, row['history_s'] = timed(device, update_history)
        previous = current
        row['selection_s'] = sum(row[k] for k in (
            'client_forward_s', 'server_profile_s', 'server_pool_s', 'readout_s'))
        row['round_core_s'] = sum(row[k] for k in (
            'selection_s', 'local_training_s', 'aggregation_s', 'validation_s', 'history_s'))
        row['val_r2'], row['val_mae'] = current['r2'], current['mae']
        row['selected_samples'] = sum(weights)
        row['forward_samples'] = len(data.X_train) if name == 'MatDCC' else 0
        rows.append(row)
        if rnd == 1 or rnd % 10 == 0:
            print(f'[Cost] {name} seed={seed} repeat={repeat} round={rnd} '
                  f'selection={row["selection_s"]:.4f}s core={row["round_core_s"]:.4f}s', flush=True)
    return rows, checks, clients


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--config', type=Path, default=CONFIG)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[13579, 24680, 31415])
    p.add_argument('--rounds', type=int, default=50)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--warmup-rounds', type=int, default=3)
    p.add_argument('--max-samples', type=int, default=90000)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--threads', type=int, default=1)
    a = p.parse_args()
    if a.rounds <= a.warmup_rounds or a.repeats < 1:
        p.error('rounds must exceed warmup-rounds; repeats must be positive')
    if not a.data_dir.exists():
        p.error('Missing real dataset; pass --data-dir. No synthetic fallback is used.')
    a.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(a.threads)
    src = load_source(a.source)
    raw = json.loads(a.config.read_text(encoding='utf-8'))
    cfg = src.ExperimentConfig()
    for key, value in raw.items():
        if key in ('stress', 'ppo', 'pool_weights', 'reward_weights'):
            setattr(cfg, key, type(getattr(cfg, key))(**value))
        else:
            setattr(cfg, key, value)
    cfg.data_dir, cfg.rounds, cfg.max_samples = str(a.data_dir), a.rounds, a.max_samples
    cfg.device = a.device
    device = torch.device(a.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no silent CPU fallback')
    model = src.MaterialMLP(cfg.input_dim)
    model_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
    env = dict(python=sys.version, platform=platform.platform(), torch=torch.__version__,
               numpy=np.__version__, pandas=pd.__version__, threads=a.threads,
               gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
               source_path=str(a.source), source_sha256=sha(a.source),
               harness_sha256=sha(__file__), config_sha256=sha(a.config),
               config=asdict(cfg), seeds=a.seeds, repeats=a.repeats,
               warmup_rounds=a.warmup_rounds,
               protocol='Supplementary serial simulator; no original-performance reproduction claim',
               exclusions=['network latency', 'offline partition/clustering from per-round time',
                           'test/group evaluation', 'FedPPO-only local-validation proxies',
                           'logging', 'untimed equivalence checks'],
               data_files=[dict(path=str(f), bytes=f.stat().st_size, sha256=sha(f))
                           for f in src.list_parquet_files(str(a.data_dir), cfg.max_files)])
    (a.output_dir / 'provenance.json').write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding='utf-8')
    communication = []
    for name, down in [('Random-K', cfg.K), ('MatDCC', cfg.num_clients)]:
        communication.append(dict(method=name, parameters=sum(p.numel() for p in model.parameters()),
                                  model_bytes=model_bytes, download_bytes=down * model_bytes,
                                  upload_bytes=cfg.K * model_bytes,
                                  model_total_bytes=(down + cfg.K) * model_bytes,
                                  modeled_dynamic_scalar_bytes=4 * (cfg.num_clients + cfg.K) if name == 'MatDCC' else 0,
                                  assumptions='full FP32 unicast, selected clients reuse current model; no compression/cache across rounds; no actual network measurement'))
    pd.DataFrame(communication).to_csv(a.output_dir / 'communication.csv', index=False)
    all_rows, all_checks, all_clients, startup = [], [], [], []
    # Warm CUDA kernels and optimizer without touching any measured trajectory.
    warm_cfg = copy.deepcopy(cfg)
    warm_ds = src.make_tensor_dataset(np.zeros((128, cfg.input_dim), np.float32), np.zeros(128, np.float32))
    for _ in range(3):
        src.local_train(src.MaterialMLP(cfg.input_dim).to(device), warm_ds, warm_cfg, device)
    for seed_index, seed in enumerate(a.seeds):
        print(f'[Prepare] real data seed={seed}', flush=True)
        data, prep_time = timed(device, lambda: src.prepare_data(cfg, seed))
        static, static_time = timed(device, lambda: static_nt(src, data, cfg))
        # Audit-only full table is never passed into the measured NT selector.
        full = src.compute_static_msp(data, cfg)
        cols = static.columns.tolist()
        np.testing.assert_allclose(static.to_numpy(float), full[cols].to_numpy(float), rtol=1e-6, atol=1e-7)
        startup.append(dict(seed=seed, data_preparation_s=prep_time, nt_static_summary_s=static_time,
                            train_samples=len(data.X_train), validation_samples=len(data.X_val),
                            clients=len(data.client_indices)))
        for repeat in range(a.repeats):
            order = ['Random-K', 'MatDCC']
            if (seed_index + repeat) % 2:
                order.reverse()
            for name in order:
                rows, checks, clients = run_method(src, data, static, full, cfg, seed,
                                                   repeat, name, device, a.warmup_rounds)
                all_rows.extend(rows); all_checks.extend(checks); all_clients.extend(clients)
                pd.DataFrame(all_rows).to_csv(a.output_dir / 'round_costs.csv', index=False)
                pd.DataFrame(all_checks).to_csv(a.output_dir / 'equivalence_checks.csv', index=False)
                pd.DataFrame(all_clients).to_csv(a.output_dir / 'selected_clients.csv', index=False)
                print(f'[Saved] {name}, seed={seed}, repeat={repeat}', flush=True)
    pd.DataFrame(startup).to_csv(a.output_dir / 'startup.csv', index=False)
    df = pd.DataFrame(all_rows)
    measured = df[df.include_in_timing]
    timing_cols = [c for c in df if c.endswith('_s')]
    by_run = measured.groupby(['method', 'seed', 'repeat'])[timing_cols].mean()
    by_run.to_csv(a.output_dir / 'timing_by_run.csv')
    # Seeds, not individual rounds, are the experimental units for dispersion.
    by_seed = by_run.groupby(['method', 'seed']).mean()
    by_seed.to_csv(a.output_dir / 'timing_by_seed.csv')
    by_seed.groupby('method').agg(['mean', 'std']).to_csv(a.output_dir / 'timing_summary.csv')
    summary = by_seed.groupby('method').mean()
    print(summary.to_string(), flush=True)
    print('Core time ratio MatDCC/Random-K:', summary.loc['MatDCC', 'round_core_s'] /
          summary.loc['Random-K', 'round_core_s'], flush=True)
    (a.output_dir / 'COMPLETE.txt').write_text('All requested runs and equivalence checks finished.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
