"""Synthetic local checks for ident.confidence. No data downloads or real panels."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np

from . import confidence as cf, panels


class ConfidenceTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.cache, self.root, self.out = (Path(folder.name)/name for name in ("cache", "root", "out"))
        (self.root/"dev").mkdir(parents=True)
        self.rng = np.random.default_rng(1)

    def fixture(self, task="CFD", layout="sparse"):
        for part, n in zip(("train", "val", "test"), (40, 20, 10)):
            if task in panels.CLIMATE:
                year, span = {"train": (1979, 2), "val": (2005, 8), "test": (2015, 3)}[part]
                group = np.array([f"{task}-{year+i//12}-{i%12+1:02d}" for i in range(span*12)])
                n = len(group)
            else:
                group = np.array([part + str(i) for i in range(n)])
            x = panels.inputs(self.rng.normal(size=(n, 20, 20)), np.zeros((20, 20)), 1., layout)
            data = dict(x=x, group=group)
            if part != "test":
                data["y"] = self.rng.normal(size=(n, 100))
            if part == "train":
                data.update(scale=np.array(2.), mean=np.zeros((20, 20)))
            path = self.cache/f"{task}.{part}.npz"
            panels.save(path, **data)
            if part == "val":
                for s in cf.SEEDS:
                    packet = dict(task=task, seed=s, arm="Resolve", panel=panels.digest(path),
                                  errors=(np.arange(n)+1).tolist())
                    (self.root/"dev"/f"{task}.Resolve.{s}.json").write_text(json.dumps(packet))
        return group

    def emit(self, g, task="CFD"):
        for s in cf.SEEDS:
            panels.save(self.root/"raw"/f"{task}.Resolve.{s}.npz",
                        errors=2.*(np.arange(len(g))+1), group=g, delta=np.zeros(len(g)//2))

    def test_dispersion_ties_and_offsets(self):
        x = np.repeat(np.array([[0.], [1.]]), 20, axis=0)
        y = np.r_[np.arange(20), np.zeros(20)][:, None]
        q = np.array([[0.], [1.]])
        d = cf.dispersion(x, y, q)
        np.testing.assert_allclose(d, [np.std(np.arange(20), ddof=1), 1.e-6])
        np.testing.assert_allclose(d, cf.dispersion(x[::-1], y[::-1]+500, q))
        np.testing.assert_allclose(d[:1], cf.dispersion(x, y, q[:1]))

    def test_rejection_ties_and_ranks(self):
        s = np.array([2., 1., 2., 3.])
        e = np.array([3., 0., 5., 8.])
        row = cf.selective(s, e)[5]
        self.assertEqual(row["accepted"], 2)
        self.assertEqual(row["rmse"], 2.)
        self.assertEqual(row["random_rmse"], 4.)
        self.assertIsNone(cf._corr(np.ones(3), np.ones(3)))
        np.testing.assert_array_equal(cf._ranks(s), [2., .5, 2., 3.5])

    def test_physical_units_and_seal(self):
        g = self.fixture()
        digest = cf.fit(self.cache, self.root, self.out)
        self.assertEqual(digest, cf.fit(self.cache, self.root, self.out))
        self.emit(g)
        with self.assertRaisesRegex(ValueError, "digest"):
            cf.score(self.cache, self.root, self.out, "bad")
        result = cf.score(self.cache, self.root, self.out, digest)
        self.assertEqual(len(result["objects"]), 2*len(g)*len(cf.SEEDS))
        self.assertEqual(len(result["selective"]), 10*len(cf.SEEDS))
        const = next(r for r in result["summary"] if r["method"] == "constant")
        self.assertEqual(const["rank"], 19)
        self.assertEqual(const["mean_width"], 76.)
        self.assertEqual(const["coverage"], 1.)
        (self.root/"dev"/"CFD.Resolve.17.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "input pin"):
            cf.score(self.cache, self.root, self.out, digest)

    def test_eight_year_limit_and_simultaneous_coverage(self):
        g = self.fixture("AIR", "dense")
        digest = cf.fit(self.cache, self.root, self.out)
        self.emit(g, "AIR")
        first = self.root/"raw"/"AIR.Resolve.17.npz"
        e = np.zeros(len(g))
        e[5] = 200.
        np.savez(first, errors=e, group=g, delta=np.zeros(len(g)//2))
        r = cf.score(self.cache, self.root, self.out, digest)
        nominal, finite = [v for v in r["summary"] if v["seed"] == 17 and v["method"] == "constant"]
        self.assertIsNone(nominal["mean_width"])
        self.assertEqual(nominal["rank"], 9)
        self.assertEqual(finite["level"], 8/9)
        self.assertEqual(finite["mean_radius"], 192.)
        self.assertEqual(finite["coverage"], 2/3)
        self.assertEqual(finite["object_coverage"], 35/36)

    def test_reject_leaky_public_or_reordered_receipts(self):
        g = self.fixture()
        digest = cf.fit(self.cache, self.root, self.out)
        self.emit(g[::-1])
        with self.assertRaisesRegex(ValueError, "group order"):
            cf.score(self.cache, self.root, self.out, digest)
        path = self.cache/"CFD.test.npz"
        np.savez(path, **panels.read(path), y=np.zeros((len(g), 100)))
        with self.assertRaisesRegex(ValueError, "unexpected fields"):
            cf.fit(self.cache, self.root, self.out)

    def formal(self):
        import torch
        from .response import Estimate
        from .classical import _layout, _observed
        g = self.fixture()
        (self.root/"weights").mkdir()
        tr, va, te = [panels.read(self.cache/f"CFD.{s}.npz") for s in ("train", "val", "test")]
        x = torch.tensor(tr["x"])
        ids, _ = _layout(x)
        m = Estimate(ids, x[:1, 1:].clone(), _observed(x, ids).mean(0, True),
                     torch.eye(100, dtype=torch.float64),
                     torch.eye(len(ids), 100, dtype=torch.float64),
                     torch.ones(100, dtype=torch.float64), [], 123)
        errors = (m.predict(torch.tensor(va["x"]))-torch.tensor(va["y"]).float()).square().mean(1).sqrt()
        pred = m.predict(torch.tensor(te["x"])).numpy()*float(tr["scale"])
        for s in cf.SEEDS:
            stem = f"CFD.Resolve.{s}"
            row = dict(task="CFD", seed=s, arm="Resolve", params=m.params, seconds=.1,
                       inference=.01, budget=90., steps=0, validation=[],
                       panel=panels.digest(self.cache/"CFD.test.npz"))
            (self.root/"dev"/(stem+".json")).write_text(json.dumps(dict(row, errors=errors.tolist())))
            torch.save(m, self.root/"weights"/(stem+".pt"))
            panels.save(self.root/"forecast"/(stem+".npz"), pred=pred, meta=np.array(json.dumps(row)))
        return g

    def test_formal_replay_and_freeze(self):
        g = self.formal()
        digest = cf.fit(self.cache, self.root, self.out)
        frozen = json.loads((self.out/"frozen.json").read_text())
        self.assertEqual(len(frozen["replay"]["forecast"]), len(cf.SEEDS))
        self.emit(g)
        cf.score(self.cache, self.root, self.out, digest)
        (self.root/"weights"/"CFD.Resolve.17.pt").write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "input pin"):
            cf.score(self.cache, self.root, self.out, digest)

    def test_formal_reject_wrong_provenance(self):
        self.formal()
        dev = self.root/"dev"/"CFD.Resolve.17.json"
        row = json.loads(dev.read_text())
        dev.write_text(json.dumps(dict(row, params=1)))
        with self.assertRaisesRegex(ValueError, "metadata"):
            cf.fit(self.cache, self.root, self.out)
        dev.write_text(json.dumps(dict(row, errors=row["errors"][::-1])))
        with self.assertRaisesRegex(ValueError, "validation error replay"):
            cf.fit(self.cache, self.root, self.out)
        dev.write_text(json.dumps(row))
        path = self.root/"forecast"/"CFD.Resolve.17.npz"
        data = panels.read(path)
        data["pred"][0, 0] += .5
        np.savez(path, **data)
        with self.assertRaisesRegex(ValueError, "public forecast replay"):
            cf.fit(self.cache, self.root, self.out)
