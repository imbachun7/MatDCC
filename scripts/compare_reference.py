"""Compare same-seed main-suite results, not single runs against 8-seed means."""
import argparse
from pathlib import Path
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--results', type=Path, required=True)
p.add_argument('--r2-tolerance', type=float, default=.02)
p.add_argument('--mae-tolerance', type=float, default=.02)
a = p.parse_args()
if not (a.results / 'COMPLETE.txt').exists():
    p.error('Run is incomplete')
reference = pd.read_csv(Path(__file__).resolve().parents[1] / 'reference/main_by_seed.csv')
current = pd.read_csv(a.results / 'summary_by_seed.csv')
keys = ['method_internal', 'seed']
cols = keys + ['final_test_r2', 'final_test_mae']
joined = current[cols].merge(reference[cols], on=keys, suffixes=('_new', '_reference'), validate='one_to_one')
if len(joined) != len(current):
    raise ValueError('Missing same-seed reference; this tool is for main-suite results only')
for metric in cols[2:]:
    joined[metric + '_delta'] = joined[metric + '_new'] - joined[metric + '_reference']
joined['within_diagnostic_tolerance'] = (joined.final_test_r2_delta.abs() <= a.r2_tolerance) & (joined.final_test_mae_delta.abs() <= a.mae_tolerance)
joined.to_csv(a.results / 'reference_comparison.csv', index=False)
print(joined.to_string(index=False))
print('Tolerances are engineering diagnostics, NOT significance or equivalence tests.')
if not joined.within_diagnostic_tolerance.all():
    raise SystemExit(2)
