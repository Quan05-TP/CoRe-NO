"""Run python -m unittest atlas.baseline_tests from the repository root."""
import unittest

import numpy as np
import torch

from .baselines import build, COMMON, EXPERTS


def _batch(n=24, k=5):
    a = dict(x=torch.rand(2, n, 8), q=torch.rand(2, 7, 2), xm=torch.ones(2, n, dtype=torch.bool),
             sx=torch.rand(2, k, 2), sy=torch.randn(2, k, 32), tm=torch.ones(2, 32, dtype=torch.bool),
             ctx=torch.randn(2, 32), cm=torch.ones(2, 4, dtype=torch.bool), w=torch.rand(2, 7),
             ymean=torch.zeros(2, 4), ystd=torch.ones(2, 4),
             smean=torch.zeros(2, 32), sstd=torch.ones(2, 32))
    a["mask"] = torch.zeros(2, k, dtype=torch.bool)
    a["mask"][1, ::2] = True
    return a


def _samples(task):
    r = np.random.default_rng(15)
    n, c = {"LDC": (90, 3), "HX": (100, 4), "Lake": (91, 1), "AR": (240, 4)}[task]
    x, q = r.random((18, n, 8), dtype=np.float32), r.random((9, 2), dtype=np.float32)
    if task == "AR":
        t = .5*(1-np.cos(np.linspace(0, np.pi, 120)))
        h = np.sqrt(t)*(1-t)*.1
        x[..., :2] = np.stack([np.r_[t, t]/8+.25, np.r_[h, -h]/4+.5], -1)
        x[..., 2:5] = [1, 40, 1]
    return [dict(x=z, q=q, y=r.normal(size=(len(q), c)).astype("f")) for z in x]


class Baselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(332)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.n_threads)

    def exercise(self, model, batch):
        y = model(batch)
        self.assertEqual(y["mean"].shape, (*batch["q"].shape[:2], 4))
        vals = [t for t in y.values() if torch.is_tensor(t)]
        if "nll" in y:
            vals.append(y["nll"](torch.randn_like(y["mean"])))
        self.assertTrue(all(torch.isfinite(t).all() for t in vals))
        if any(p.requires_grad for p in model.parameters()):
            sum(t.square().mean() for t in vals).backward()
            g = [p.grad for p in model.parameters() if p.grad is not None]
            self.assertTrue(g and all(torch.isfinite(t).all() for t in g))
        model.eval()
        with torch.no_grad():
            ref = model(batch)
            part = dict(batch, q=batch["q"][:, :2], w=batch["w"][:, :2],
                        sy=batch["sy"].masked_fill(~batch["mask"][..., None], float("nan")))
            part["x"] = batch["x"].masked_fill(~batch["xm"][..., None], float("nan"))
            # Real reveal masks, including an all-missing object; unrevealed
            # values and padded nodes must not affect conditional predictions.
            z = model(part)
            for key in ("mean", "var"):
                if key in ref:
                    torch.testing.assert_close(z[key], ref[key][:, :2], atol=2e-4, rtol=2e-4)
            if "gain" in z:
                self.assertEqual(z["gain"].shape, batch["mask"].shape)
                self.assertTrue(torch.isfinite(z["gain"]).all())

    def test_common_and_mesh(self):
        for name in COMMON + ("XGAOT", "XRIGNO", "MGN_history"):
            with self.subTest(name=name):
                b = _batch()
                b["xm"][1, -2:] = False
                self.exercise(build(name, {"XGAOT": "EL", "XRIGNO": "PO"}.get(name, "CY")), b)

    def test_legacy_experts(self):
        for task in ("Lake", "LDC", "HX", "AR"):
            for name in EXPERTS[task]:
                with self.subTest(name=name):
                    source = _samples(task)
                    b = _batch(len(source[0]["x"]), 32 if task == "AR" else 0)
                    b["x"] = torch.tensor(np.stack([s["x"] for s in source[:2]]))
                    b["q"] = torch.tensor(source[0]["q"][:7])[None].expand(2, -1, -1)
                    if task == "AR":
                        b["sx"] = b["x"][:, 2::7, :2][:, :32]
                    self.exercise(build(name, task, train=source), b)

    def test_pressure_revelation(self):
        # For fixed public geometry, adding a measurement cannot increase
        # variance for a learned single-component linear Gaussian.
        b = _batch()
        net = build("GlobalGaussian", "CY").eval()
        prior = net(dict(b, mask=torch.zeros_like(b["mask"])))["var"]
        post = net(b)["var"]
        self.assertTrue((prior+1e-5 >= post).all())
        self.assertLess(post[1].sum(), prior[1].sum())

    def test_coarse(self):
        for task in ("Darcy", "Transport"):
            with self.subTest(task=task):
                b = _batch(32, 32)
                self.exercise(build("CoarseDA", task, "A"), b)
