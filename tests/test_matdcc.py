"""Paper-core contract and differential tests against archived NT construction."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from matdcc import MatDCC, MatDCCConfig, quantile_bins
from run_experiment import load_engine, load_config


class MatDCCTests(unittest.TestCase):
    def test_archived_pool_equivalence(self):
        e = load_engine('main')
        cfg = load_config(e, 'main')
        for seed in range(10):
            rng = np.random.default_rng(seed)
            p = e.pd.DataFrame(dict(client_id=np.arange(40), sample_size=rng.integers(1,100,40),
                rare_element_ratio=rng.random(40), material_cluster_entropy=rng.random(40),
                structure_mean_0=rng.random(40), structure_var_0=rng.random(40),
                risk_score=rng.random(40), under_selected_score=rng.random(40)))
            x = np.column_stack([p.sample_size, p.rare_element_ratio, p.material_cluster_entropy,
                                 (abs(p.structure_mean_0)+abs(p.structure_var_0))/2])
            core = MatDCC(x)
            for round_index in (1, 2, 25, 50):
                new = core.pool_from_scores(p.risk_score, p.under_selected_score, round_index)
                old = e.build_stage1_profile7_cover8_pool(p, cfg, round_index,
                    np.random.default_rng(0), privacy_mode='no_target')
                self.assertEqual(new.client_ids.tolist(), old.client_id.tolist())
                np.testing.assert_allclose(new.anchor[new.client_ids], old.stage1_anchor_score, atol=1e-14)
                self.assertEqual(core.sample(new, np.random.default_rng(123)).tolist(),
                    np.random.default_rng(123).choice(old.client_id, 5, replace=False).tolist())

    def test_history_and_risk(self):
        s = MatDCC(np.ones((20,4)))
        before = s.build_pool(np.zeros(20), np.zeros(20), 1)
        self.assertTrue(np.all(before.utility == 0))
        self.assertTrue(np.all(before.risk == 0))
        self.assertEqual(len(set(before.client_ids)),15)
        selected = s.sample(before, np.random.default_rng(0))
        s.update(selected, np.ones(5), 0.1)
        self.assertEqual(s.selection_counts.sum(),5)
        np.testing.assert_allclose(s.historical_gain[selected],0.02)
        self.assertEqual(np.count_nonzero(s.update_norms),5)
        after = s.build_pool(np.zeros(20), np.zeros(20), 2)
        self.assertEqual(s.selection_counts.sum(),5)
        self.assertTrue(np.all(np.isfinite(after.anchor)))
        self.assertEqual(set(r['source'] for r in before.trace), {'utility','fallback'})

    def test_bins_and_validation(self):
        self.assertEqual(quantile_bins(np.ones(10)).tolist(), [0]*10)
        s = MatDCC(np.arange(80).reshape(20,4))
        with self.assertRaises(ValueError):
            s.build_pool(np.zeros(20), np.zeros(20), 0)
        with self.assertRaises(ValueError):
            s.build_pool(np.zeros(20), np.full(20,2.), 1)
        with self.assertRaises(ValueError):
            MatDCC(np.full((20,4),np.nan))
        with self.assertRaises(ValueError):
            MatDCCConfig(utility_fraction=2)


if __name__ == '__main__':
    unittest.main()
