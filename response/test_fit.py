"""CPU checks with small synthetic source splits and no test directory."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from atlas.baseline_operators import compact
from atlas.episodes import Stream, reveal
from . import fit
from .batch import train_batch, validation_batches


class Probe(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.level = torch.nn.Parameter(torch.tensor(0.))
        self.calls = []
        self.nll_calls = 0

    def forward(self, b):
        self.calls.append((self.training, b))
        level = self.level + b["mask"].sum(1) / 16
        mean = level[:, None, None].expand(-1, b["q"].size(1), 4)
        def nll(y):
            self.nll_calls += 1
            return self.level + 2.
        return dict(mean=mean, nll=nll, aux=self.level + 3.)


class FitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"runs"
        self.row = dict(id="tiny.7", task="CY", domains=["CY"], track="single",
                        model="GlobalGaussian", seed=7, lr=.001, config="C",
                        steps=4, seconds=60., budget="steps", validation_count=2,
                        batch_size=2, support_count=2)
        for name, k, n in (("CY", 32, 3), ("HX", 0, 1)):
            for split, ids in (("train", range(8)), ("val", range(8, 8+n))):
                folder = self.root/name/split
                folder.mkdir(parents=True)
                for i in ids:
                    x = np.zeros((1 + i%2, 8), dtype="f")
                    x[:, 2] = i
                    np.savez(folder/f"{i:03d}.npz", x=x, q=np.zeros((2, 2)), group=str(i),
                             w=np.array([1., 2.]), y=np.full((2, 2), i, dtype="f"),
                             sx=np.zeros((k, 2)), sy=np.full((k, 1), i, dtype="f"))

    def _run(self, probe, **changes):
        with patch.object(fit, "build_model", return_value=probe):
            return fit.fit(dict(self.row, **changes), self.root, self.out, "cpu")

    def test_paired_steps_validation_and_commit(self):
        probe = Probe()
        result = self._run(probe, track="transfer")
        self.assertEqual(result["steps"], 4)
        self.assertEqual([r["step"] for r in result["history"]], [2, 4])
        self.assertEqual(result["val"], min(r["val_K16"] for r in result["history"]))
        self.assertEqual(probe.nll_calls, 0)
        masks = [b for training, b in probe.calls if training]
        self.assertEqual(len(masks), 8)
        for first, second in zip(masks[::2], masks[1::2]):
            self.assertIs(first["support"], second["support"])
            self.assertFalse(first["sy"][~first["mask"]].any())
            self.assertFalse((first["mask"] & ~second["mask"]).any())
            self.assertTrue(((first["mask"] ^ second["mask"]).sum(1) == 1).all())
        self.assertFalse(any(b["acquisition"] for _, b in probe.calls))
        self.assertEqual({int(b["mask"].sum(1)[0]) for flag,b in probe.calls if not flag}, {0,16})
        receipt = self.out/"done"/"tiny.7.json"
        self.assertEqual(result, json.loads(receipt.read_text()))
        state = torch.load(self.out/"weights"/"tiny.7.pt", map_location="cpu", weights_only=True)
        probe.load_state_dict(state)
        self.assertEqual(self._run(probe, track="transfer"), result)
        with self.assertRaisesRegex(ValueError, "run id"):
            self._run(probe, seed=8)

    def test_native_only_nll_and_aux(self):
        streams = Stream(self.root, ["CY"], "cpu")
        sample = train_batch(streams, self.row, 1)
        probe = Probe()
        mse = fit._backward(probe, sample, self.row)
        self.assertEqual(probe.nll_calls, 0)
        native = fit._backward(probe, sample, dict(self.row, objective="native"))
        self.assertEqual(probe.nll_calls, 2)
        self.assertAlmostEqual(float(native - mse), 3.2, places=5)
        aux = fit._backward(probe, sample, dict(self.row, model="Response"))
        self.assertAlmostEqual(float(aux - mse), 3., places=5)
        self.assertEqual(probe.nll_calls, 2)

    def test_macro_weight_and_zero_sensor(self):
        streams = Stream(self.root, ["HX", "CY"], "cpu")
        row = dict(self.row, domains=["HX", "CY"], track="joint")
        probe = Probe()
        val = fit.validate(probe, streams, row)
        self.assertTrue(probe.training)
        self.assertEqual(len(probe.calls), 5)
        hx, cy = (val["by_domain"][name] for name in ("HX", "CY"))
        self.assertEqual(hx["K0"], hx["K16"])
        self.assertAlmostEqual(val["val"], (hx["K16"] + cy["K16"])/2)
        self.assertAlmostEqual(val["val_K0"] - val["val_K16"], .5, places=5)

    def test_real_baseline_with_nested_support_and_padding(self):
        streams = Stream(self.root, ["CY"], "cpu")
        row = dict(self.row, track="transfer")
        _, b, y, sy = next(validation_batches(streams, row))
        self.assertFalse(b["xm"].all())
        self.assertTrue(all(d["support"] is b["support"] for d in compact(b)))
        model = fit.build_model(row, streams, "cpu")
        prediction = model(reveal(b, sy, fit.uniform(sy)))["mean"]
        self.assertEqual(prediction.shape, y.shape)
        self.assertTrue(torch.isfinite(prediction).all())
        prediction.mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_response_and_pairtnp_end_to_end(self):
        for name, track in (("Response", "single"), ("PairTNP", "transfer")):
            row = dict(self.row, model=name, id=name, track=track, steps=1, validation_count=1)
            result = fit.fit(row, self.root, self.out, "cpu")
            streams = Stream(self.root, row["domains"], "cpu")
            model = fit.build_model(row, streams, "cpu")
            state = torch.load(self.out/"weights"/f"{name}.pt", map_location="cpu", weights_only=True)
            model.load_state_dict(state)
            reloaded = fit.validate(model, streams, row)
            for k in ("val_K0", "val_K16"):
                self.assertAlmostEqual(reloaded[k], result[k], places=6)

    def test_time_charges_setup_and_validation(self):
        clock = [0.]
        def setup(*args):
            clock[0] += 2.
            return Probe()
        def batch(*args):
            clock[0] += 1.
            return train_batch(*args)
        def check(*args):
            clock[0] += 1.
            return validate(*args)
        validate = fit.validate
        row = dict(self.row, budget="time", steps=100, seconds=10.)
        with patch.object(fit, "time") as time, patch.object(fit, "build_model", setup), \
                patch.object(fit, "train_batch", batch), patch.object(fit, "validate", check):
            time.monotonic.side_effect = lambda: clock[0]
            result = fit.fit(row, self.root, self.out, "cpu")
            self.assertEqual(result["setup_seconds"], 2.)
            self.assertEqual(result["seconds"], 10.)
            self.assertEqual(result["steps"], 6)
            with self.assertRaisesRegex(RuntimeError, "safety limit"):
                fit.fit(dict(row, id="limit", steps=2), self.root, self.out, "cpu")
            with self.assertRaises(TimeoutError):
                fit.fit(dict(row, id="slow", seconds=1.), self.root, self.out, "cpu")
        self.assertFalse((self.out/"done"/"limit.json").exists())
        self.assertFalse((self.out/"done"/"slow.json").exists())

    def test_nonfinite_does_not_publish(self):
        probe = Probe()
        probe.level.detach().fill_(float("inf"))
        with self.assertRaises(FloatingPointError):
            self._run(probe)
        self.assertFalse((self.out/"done"/"tiny.7.json").exists())

    def test_slow_validation_keeps_timed_score_but_cannot_shorten_exposure(self):
        clock = [0.]
        def batch(*args):
            clock[0] += 1.
            return train_batch(*args)
        def check(*args):
            clock[0] += 6.
            return validate(*args)
        validate = fit.validate
        with patch.object(fit, "time") as time, patch.object(fit, "train_batch", batch), \
                patch.object(fit, "validate", check):
            time.monotonic.side_effect = lambda: clock[0]
            timed = self._run(Probe(), budget="time", steps=50, seconds=10.)
            self.assertEqual(timed["steps"], 5)
            self.assertEqual(timed["checks"], 1)
            self.assertEqual(timed["requested_checks"], 2)
            self.assertEqual(timed["overrun_seconds"], 1.)
            with self.assertRaises(TimeoutError):
                self._run(Probe(), id="exposure", budget="steps", steps=10, seconds=10.)
        self.assertFalse((self.out/"done"/"exposure.json").exists())


if __name__ == "__main__":
    unittest.main()
