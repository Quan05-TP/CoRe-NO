"""Synthetic checks of the paired comparisons. No file-backed data required."""
import unittest
from .test_shared_center import fixture
from .shared_center_run import np, scores, adaptive, run_model, ARMS
from .shared_center_report import paired
from .shared_center_adaptive import operator, MODES


class TestControls(unittest.TestCase):
    def test_schedules_and_crossed_bootstrap(self):
        v = np.random.default_rng(407).uniform(.5, 3., size=(12, 96))
        draws = paired(np.stack((v, v, 2*v, v*.5)))
        np.testing.assert_allclose(draws, np.broadcast_to(
            np.array([0., 0., 50., -100.])[:, None], draws.shape), atol=1.e-9)
        self.assertEqual(ARMS['shared'], {})

    def test_scores_decompose(self):
        a = np.arange(48.).reshape(4, 4, 3)
        m = scores(a, np.zeros_like(a), np.ones(3))
        actual = np.mean(np.array(m['groups'])**2)
        expected = np.mean(np.add(m['template_mse'], m['response_mse']))
        self.assertAlmostEqual(actual, expected)

    def test_prior_control_reproduces_legacy60(self):
        s, z = fixture('full', 3)
        x, d = adaptive(s, z, True)
        self.assertEqual(d['atoms'], 60)
        np.testing.assert_allclose(operator(s, z, False, False, False), x, atol=1.e-8)
        for arg in MODES.values():
            self.assertTrue(np.isfinite(operator(s, z, *arg)).all())

    def test_adaptive_targets(self):
        s, z = fixture('full', 3)
        with self.assertRaises(ValueError):
            operator(s, dict(z, y=None), True, True, False)
        for mode in ('adaptive', 'adaptive60', 'stretch', 'shared'):
            with self.assertRaises(ValueError):
                run_model(s, dict(z, sy=np.ones((4, 1, 3))), mode)


if __name__ == '__main__':
    unittest.main()
