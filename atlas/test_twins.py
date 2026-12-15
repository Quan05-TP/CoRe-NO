"""Regression checks for the mathematical and public data contracts."""
import unittest
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .twins import COUNTS, TINY, _jobs, _darcy, _transport, _march_scipy, _march, solve


class TwinPhysics(unittest.TestCase):
    def test_scipy_adi_matches_line_recurrence(self):
        # Windows MKL LAPACK and Torch can each bundle the OpenMP DLL.
        # Exercise CPU-only compilation in the standalone prep process.
        if sys.platform=="win32" and "torch" in sys.modules:
            subprocess.run([sys.executable, "-m", "unittest",
                            "atlas.test_twins.TwinPhysics.test_scipy_adi_matches_line_recurrence"],
                           check=True)
            return
        drive = np.linspace(.9, 1.2, 32)
        with patch("atlas.twins._advance", _march):
            expected = solve("Transport", 8767, drive, n=32, layout=4, topology=True)
        with patch("atlas.twins._advance", _march_scipy):
            actual = solve("Transport", 8767, drive, n=32, layout=4, topology=True)
        for a,b in zip(expected, actual):
            np.testing.assert_allclose(a,b,atol=1.e-8,rtol=1.e-6)

    def test_affine_darcy(self):
        # p(0)=1, p(1)=0, no transverse flow; u=k exactly on a cell grid.
        n = 32
        field, sy = _darcy(np.full((n, n), 10.), np.ones(32), False, None)
        np.testing.assert_allclose(field[0, :, 0], 1.-(np.arange(n)+.5)/n)
        np.testing.assert_allclose(field[..., 1], 10.)
        np.testing.assert_allclose(field[..., 2], 0., atol=1e-10)
        np.testing.assert_allclose(sy[:, 0], np.repeat([-10., 10.], 16))

    def test_planar_transport(self):
        n = 32
        psi = np.tile(np.arange(n+1)[:, None]/n, (1, n+1))
        field, sy = _transport(psi, 50., np.ones(32), False, None)
        np.testing.assert_allclose(field.std(axis=0), 0., atol=1e-8)
        np.testing.assert_allclose(sy[:, -1], field[:, -1, 0])
        self.assertGreater(sy[:, -1].mean(), .1)
        self.assertLess(sy[:, 0].mean(), 1e-7)

    def test_blind_cavity(self):
        for task in ("Darcy", "Transport"):
            with self.subTest(task=task):
                a, u = solve(task, 61, np.ones(32), 32, world=0, null=True)
                b, v = solve(task, 61, np.ones(32), 32, world=1, null=True)
                np.testing.assert_array_equal(u, v)
                self.assertGreater(np.linalg.norm(a-b), 0.)
                a[12:20, 12:20] = b[12:20, 12:20]
                np.testing.assert_array_equal(a, b)
                _, u = solve(task, 61, np.ones(32), 32, world=0)
                _, v = solve(task, 61, np.ones(32), 32, world=1)
                self.assertGreater(np.linalg.norm(u-v), 1e-6)

    def test_split_shape(self):
        for tiny, targets in [(False, COUNTS), (True, TINY)]:
            jobs = list(_jobs(Path("."), "Darcy", tiny))
            self.assertEqual(len(set(jobs)), len(jobs))
            for part in ("train", "val", "test"):
                count = sum(6 if part=="test" and layer!="null" and i<(1 if tiny else 64)
                            else 2 for _, _, split, layer, i, _ in jobs if split==part)
                self.assertEqual(count, targets[part])
