import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiment import load_engine, load_config, METHODS, SUITES


class RunnerTests(unittest.TestCase):
    def test_configs(self):
        for suite in SUITES:
            engine = load_engine(suite)
            cfg = load_config(engine, suite)
            self.assertEqual((cfg.num_clients, cfg.K, cfg.M, cfg.rounds), (40, 5, 15, 50))
            self.assertFalse(cfg.stress.quantity_imbalance)
            for name in SUITES[suite]:
                self.assertIn(METHODS[name], cfg.methods)

    def test_no_target_invariance(self):
        e = load_engine('main')
        cfg = load_config(e, 'main')
        rng = e.np.random.default_rng(23)
        p = e.pd.DataFrame(dict(client_id=range(40), sample_size=rng.integers(20,200,40),
            rare_element_ratio=rng.random(40), material_cluster_entropy=rng.random(40),
            structure_mean_0=rng.random(40), structure_var_0=rng.random(40),
            risk_score=rng.random(40), under_selected_score=rng.random(40)))
        def pool(x):
            return e.build_stage1_profile7_cover8_pool(x, cfg, 1,
                e.np.random.default_rng(0), privacy_mode='no_target')
        first = pool(p)
        p['target_mean'] = rng.normal(size=40) * 100
        p['target_std'] = rng.random(40) * 100
        p['is_stressed'] = True
        self.assertEqual(first.client_id.tolist(), pool(p).client_id.tolist())
        self.assertEqual(first.client_id.nunique(), 15)


if __name__ == '__main__':
    unittest.main()
