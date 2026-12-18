"""Synthetic CPU exercise of the source-only transfer worker."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import audit, neural, panels, runner, transfer, zero


def _fixtures(root, layout, family):
    src, pure = root/"cache"/layout, root/"pure"/layout
    for d in (src, pure):
        d.mkdir(parents=True)
    (pure/"EXTERIOR_ONLY").touch()
    rng = np.random.default_rng(221)
    for i, task in enumerate(panels.TASKS):
        held = task in transfer.FOLDS[family]
        n = 3 if held else 16
        field = 30*i + 2*rng.normal(size=(n, 20, 20))
        g = np.array([task+"-"+str(k) for k in range(n)])
        if held:
            x = panels.inputs(field, np.zeros((20, 20)), 1., layout)
            np.savez(pure/(task+".test.npz"), x=x, group=g)
        else:
            mean = field.mean(0)
            scale = np.float64(2.)
            x = panels.inputs(field, mean, scale, layout)
            y = ((field[:, panels.CORE]-mean[panels.CORE])/scale).astype("f4")
            np.savez(src/(task+".train.npz"), x=x, group=g, y=y, mean=mean, scale=scale)
    return [str(root/p) for p in ("cache", "pure", "out")] + [
        "--device", "cpu", "--slot", "0", "--steps", "2", "--batch", "4",
        "--layout", layout, "--families", family]


class ZeroTests(unittest.TestCase):
    def test_shared_forecasts_and_replay(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            argv = _fixtures(root, "sparse", "climate")
            with redirect_stdout(StringIO()), patch.object(zero, "_fit", wraps=zero._fit) as fit:
                zero.main(argv)
            self.assertEqual(fit.call_count, 11)
            self.assertEqual(set(zero.ARMS), set(runner.BASE) | {"Resolve"})
            self.assertEqual(len(list((root/"out"/"forecast").iterdir())), 33)
            self.assertEqual(len(list((root/"out"/"weights").iterdir())), 11)
            for task in panels.CLIMATE:
                raw = root/"pure"/"sparse"/(task+".test.npz")
                xn, mu, sd = transfer.views(panels.read(raw)["x"])
                for arm in zero.ARMS:
                    key = (task, arm, runner.SEEDS[0])
                    path = root/"out"/"forecast"/f"{task}.{arm}.{key[2]}.npz"
                    _, (meta, pred) = audit._forecast(path, key, panels.digest(raw), 3, 2)
                    self.assertEqual(meta["n_train"], 56)
                    self.assertEqual(meta["n_validation"], 8)
                    self.assertTrue(set(meta["sources"]).isdisjoint(panels.CLIMATE))
                    self.assertEqual(meta["steps"], 2 if arm in neural.ARMS else 0)
                    self.assertEqual(meta["fit"], f"climate.{arm}.{key[2]}")
                    weights = root/"out"/meta["weight"]
                    self.assertEqual(panels.digest(weights), meta["weight_sha256"])
                    if task == "AIR":
                        model = torch.load(weights, map_location="cpu", weights_only=False)
                        if arm in neural.ARMS:
                            state, model = model, neural.build(arm).eval()
                            model.load_state_dict(state)
                        restored, _ = zero._predict(arm, model, torch.from_numpy(xn), mu, sd)
                        np.testing.assert_allclose(pred, restored, atol=1.e-6)

    def test_source_partition_and_invalid_raw(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            _fixtures(root, "dense", "Solid")
            data, info = zero._split(root/"cache", "dense", "Solid")
            x, y = transfer.source(root/"cache", "dense", "Solid")
            self.assertEqual(info["n_train"], 84)
            for i, expected in enumerate((x, y)):
                np.testing.assert_array_equal(data[i], expected[:84])
                np.testing.assert_array_equal(data[2+i], expected[84:])
            pure = root/"pure"
            path = pure/"dense"/"Solid.test.npz"
            packet = panels.read(path)
            np.savez(path, **packet, y=np.zeros(3))
            with self.assertRaisesRegex(ValueError, "only x"):
                zero._query(pure, "dense", "Solid")
            packet["x"][0, 0, 9, 9] = 1.
            np.savez(path, **packet)
            with self.assertRaisesRegex(ValueError, "hidden"):
                zero._query(pure, "dense", "Solid")

    def test_source_blocks(self):
        for k in (3, 4):
            x = torch.zeros(7 * 32 * 6, 1)
            fold = zero._partition(x, k, 19)
            self.assertEqual(set(fold.tolist()), set(range(k)))
            for block in fold.reshape(7, -1):
                self.assertEqual(block.unique().numel(), 1)
        with self.assertRaises(ValueError):
            zero._partition(torch.zeros(15), 3, 1)

    def test_cap_fails_closed(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            argv = _fixtures(root, "sparse", "RB")
            with redirect_stdout(StringIO()), self.assertRaisesRegex(RuntimeError, "exceeded cap"):
                zero.main(argv+["--budget", "1.e-12"])
            self.assertFalse(list((root/"out"/"forecast").iterdir()))
            self.assertFalse(list((root/"out"/"weights").iterdir()))


if __name__ == "__main__":
    unittest.main()
