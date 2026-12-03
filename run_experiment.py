"""Portable runner using archived configurations rather than legacy CLI defaults."""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
METHODS = {
    'matdcc': 'stage1_notarget_random', 'random': 'random_k',
    'oort': 'top_loss_oort', 'fedppo': 'fedppo_adapted',
    'stratified': 'stage1_notarget_stratified_random',
    'utility': 'stage1_notarget_utility_only_random',
    'coverage': 'stage1_notarget_coverage_only_random',
    'risk-free': 'stage1_notarget_norisk_random',
    'static': 'stage1_notarget_staticpool_random',
    'dimshuffle': 'stage1_notarget_dimshuffle_random',
    'facility': 'profile_flpool_random', 'clustered': 'profile_clusteredpool_random',
    'oort-pool': 'oort_pool_random', 'matdcc-oort': 'stage1_notarget_oort',
    'matdcc-fedppo': 'stage1_notarget_fedppo',
}
SUITES = {
    'main': ['random', 'oort', 'fedppo', 'matdcc', 'stratified', 'utility',
             'coverage', 'risk-free', 'static', 'dimshuffle'],
    'external': ['facility', 'clustered', 'oort-pool'],
    'oort': ['oort', 'matdcc-oort'],
    'fedppo': ['fedppo', 'matdcc-fedppo'],
}


def load_engine(suite):
    path = ROOT / 'src' / f'{suite}_engine.py'
    spec = importlib.util.spec_from_file_location(f'matdcc_{suite}', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_config(engine, suite):
    raw = json.loads((ROOT / 'configs' / f'{suite}.json').read_text(encoding='utf-8'))
    cfg = engine.ExperimentConfig()
    for key, value in raw.items():
        if key in ('stress', 'ppo', 'pool_weights', 'reward_weights'):
            value = type(getattr(cfg, key))(**value)
        setattr(cfg, key, value)
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--suite', choices=SUITES, default='main')
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--seed', type=int, nargs='+', default=[13579])
    p.add_argument('--methods', nargs='+', choices=METHODS)
    p.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--smoke', action='store_true', help='4000 samples/3 rounds; not paper results')
    a = p.parse_args()
    names = a.methods or SUITES[a.suite]
    if any(name not in SUITES[a.suite] for name in names):
        p.error('Requested method does not belong to this suite')
    if not a.data_dir.is_dir():
        p.error('Dataset directory does not exist')
    if a.output_dir.exists():
        p.error('Output directory already exists; choose a new directory')
    engine = load_engine(a.suite)
    if a.device == 'cuda' and not engine.torch.cuda.is_available():
        p.error('CUDA unavailable; explicitly choose --device cpu')
    engine.torch.set_num_threads(a.threads)
    cfg = load_config(engine, a.suite)
    cfg.methods = [METHODS[n] for n in names]
    cfg.seeds, cfg.device = a.seed, a.device
    cfg.data_dir, cfg.output_dir = str(a.data_dir.resolve()), str(a.output_dir.resolve())
    if a.smoke:
        cfg.max_samples, cfg.rounds = 4000, 3
    # Display names only. Internal names/RNG offsets remain unchanged.
    engine.PAPER_METHOD['stage1_notarget_random'] = 'MatDCC'
    engine.PAPER_METHOD['stage1_notarget_oort'] = 'MatDCC-Oort'
    engine.PAPER_METHOD['stage1_notarget_fedppo'] = 'MatDCC-FedPPO'
    a.output_dir.mkdir(parents=True)
    source = ROOT / 'src' / f'{a.suite}_engine.py'
    meta = dict(suite=a.suite, python=sys.version, platform=platform.platform(),
                torch=engine.torch.__version__, threads=a.threads, smoke=a.smoke,
                engine_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                config=asdict(cfg))
    (a.output_dir / 'run_manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    engine.run_experiment(cfg)
    # Paper whiskers are sample SD; legacy summary_mean_std uses population SD.
    df = engine.pd.read_csv(a.output_dir / 'summary_by_seed.csv')
    cols = [k for k in ['final_test_r2', 'final_test_mae', 'auc_test_r2', 'tail_mae'] if k in df]
    df.groupby('method_internal')[cols].agg(['count', 'mean', 'std']).to_csv(
        a.output_dir / 'paper_summary_sample_sd.csv')
    (a.output_dir / 'COMPLETE.txt').write_text('Requested run completed.\n', encoding='utf-8')


if __name__ == '__main__':
    main()
