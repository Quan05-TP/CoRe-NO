"""Numerical response checks with synthetic inputs only."""
from contextlib import redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import panels, pure, response as r


def _draw(layout, n, seed):
    gen = torch.Generator().manual_seed(seed)
    mask = torch.from_numpy(panels.sensor(layout))
    x = torch.zeros(n, 3, 20, 20)
    x[:, 1:] = mask
    x[:, 0, mask] = torch.randn(n, int(mask.sum()), generator=gen)
    y = torch.randn(n, 100, generator=gen)
    return x, y


class ResponseChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_dct_orthonormal_bands_and_energy(self):
        q, band = r.basis("cpu")
        torch.testing.assert_close(q.T@q, torch.eye(100,dtype=q.dtype), atol=1.e-13, rtol=0)
        torch.testing.assert_close(q[:, 0], q.new_full((100,), .1))
        self.assertEqual(band.bincount().tolist(), [1, 3, 12, 33, 51])
        self.assertEqual(band.reshape(10, 10)[0].tolist(), [0,1,2,2,3,3,3,4,4,4])
        z = torch.arange(100,dtype=q.dtype)
        torch.testing.assert_close((z@q).square().sum(), z.square().sum())

    def test_simplex_and_per_band_optimal_mixture(self):
        q, band = r.basis("cpu")
        # Two opposite errors. Their unique zero-risk convex combination
        # places (b+1)/(b+2) mass on candidate 0 within frequency band b.
        y = q.new_ones((9, 100))
        y[:, 1] = torch.arange(9)
        e = torch.stack((q.new_ones(100), -band.double()-1))
        oof = y + (e@q.T)[:, None]
        w = r.weights(oof, y, q, band, "Resolve")
        self.assertTrue((w >= 0).all())
        torch.testing.assert_close(w.sum(1), q.new_ones(100))
        torch.testing.assert_close(w[:, 0], (band.double()+1)/(band.double()+2))
        expected = (((oof@q)*w.T[:, None]).sum(0))@q.T
        torch.testing.assert_close(expected, y)
        no_screen = r.weights(oof, y, q, band, "NoScreen")
        self.assertTrue((no_screen == no_screen.round()).all())
        for arm in ("Uniform", "Single"):
            w = r.weights(oof, y, q, band, arm)
            torch.testing.assert_close(w, w[:1].expand_as(w))
            if arm == "Single":
                self.assertTrue((w[:, 0] == 1).all())

    def test_out_of_fold_training_alignment_and_weight_input(self):
        x, y = _draw("sparse", 23, 101)
        mask = x[0, 1].bool()
        visible = x[:, 0, mask]
        visible[:, 0] = torch.arange(len(x))
        x[:, 0, mask] = visible
        lib = r.library
        assembled = []
        split = torch.arange(len(x))//6
        def record(z, labels, query, *args):
            ids, held = z[:, 0].long(), query[:, 0].long()
            self.assertFalse(set(ids.tolist()).intersection(held.tolist()))
            self.assertEqual(sorted(torch.cat((ids,held)).tolist()), list(range(len(x))))
            torch.testing.assert_close(labels, y[ids].double())
            bank = lib(z, labels, query, *args)
            assembled.append((held, bank.clone()))
            return bank
        with patch.object(r, "library", side_effect=record), patch.object(r, "weights", wraps=r.weights) as mix:
            r.fit("Resolve", x, y, 17, split)
        self.assertEqual(len(assembled), 4)
        mix.assert_called_once()
        oof, labels = mix.call_args.args[:2]
        torch.testing.assert_close(labels, y.double())
        self.assertEqual(sorted(torch.cat([v for v,_ in assembled]).tolist()), list(range(len(x))))
        for i,(held, bank) in enumerate(assembled):
            torch.testing.assert_close(held, torch.where(split == i)[0])
            torch.testing.assert_close(oof[:, held], bank)
        with self.assertRaises(ValueError):
            r.fit("Resolve", x, y, 17, split%3)

    def test_compiled_estimate_equals_explicit_linear_and_kernel_bank(self):
        x, y = _draw("sparse", 25, 17)
        tx, _ = _draw("sparse", 7, 99)
        ids, mid = r._layout(x)
        q, band = r.basis("cpu")
        bank = r.library(r._observed(x, ids), y.double(), r._observed(tx, ids), ids, mid, "Resolve")
        # Force a nonzero component of every kernel, including the intercept.
        a = torch.arange(1, len(bank)+1, dtype=q.dtype)
        w = torch.stack([a.roll(int(b)) for b in band])/a.sum()
        expected = ((bank@q)*w.T[:, None]).sum(0)@q.T
        with patch.object(r, "weights", return_value=w):
            m = r.fit("Resolve", x, y, 41)
        self.assertGreater(len(m.kernels), 0)
        torch.testing.assert_close(m.predict(tx), expected.float(), atol=1.e-6, rtol=1.e-6)

    def test_hidden_values_isolation_and_replay(self):
        for layout in ("dense", "sparse"):
            x, y = _draw(layout, 18, 139)
            q, _ = _draw(layout, 5, 131)
            m = r.fit("Resolve", x, y, 61)
            expected = m.predict(q)
            self.assertTrue(torch.isfinite(expected).all())
            x[:, 0].masked_fill_(x[:, 1] == 0, float("nan"))
            q[:, 0].masked_fill_(q[:, 1] == 0, float("nan"))
            other = r.fit("Resolve", x, y, 61)
            torch.testing.assert_close(other.predict(q), expected)
            q[2:, 0] = 1024.
            torch.testing.assert_close(other.predict(q)[:2], expected[:2])
            stream = BytesIO()
            torch.save(other, stream)
            stream.seek(0)
            replay = torch.load(stream, map_location="cpu", weights_only=False)
            torch.testing.assert_close(replay.predict(q[:2]), expected[:2])
            q[:, 1, 10, 10] = 1.
            with self.assertRaises(ValueError):
                replay.predict(q)
            with self.assertRaises(ValueError):
                r.fit("Resolve", q, y[:len(q)], 61)

    def test_raw_export_no_core_overlap(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            group = np.array(["s0", "s1"])
            field = np.random.default_rng(42).normal(size=(2, 32, 128))
            base = panels.coarsen(field)
            field[:, 8:24, 32:96] = np.nan
            np.savez(root/"Solid.test.npz", field=field, group=group)
            with redirect_stdout(StringIO()):
                pure.export(root, root/"raw", ["Solid"])
            for layout in ("dense", "sparse"):
                d = panels.read(root/"raw"/layout/"Solid.test.npz")
                self.assertEqual(set(d), {"x", "group"})
                np.testing.assert_array_equal(d["group"], group)
                mask = panels.sensor(layout)
                np.testing.assert_array_equal(d["x"][:, 0, mask], base[:, mask].astype("f4"))
                self.assertFalse(d["x"][:, :, ~mask].any())


if __name__ == "__main__":
    unittest.main()
