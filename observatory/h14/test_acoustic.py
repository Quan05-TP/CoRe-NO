"""H14 acoustic curation tests. No network or real target access."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from . import acoustic as ac


class AcousticAudit(unittest.TestCase):
    def test_holdout(self):
        doc = ac.plan()
        g = doc["groups"]
        self.assertEqual([len(g[k]) for k in ("train", "val", "cal", "test")], [32, 16, 16, 64])
        self.assertTrue(set(g["test"]).isdisjoint(ac.exclusions()))
        self.assertTrue(all("_chunk_13-" in s for s in g["test"]))
        self.assertEqual(doc["extra"] + doc["history"], [10, 18, 26, 34, *range(42, 51)])
        self.assertEqual(doc["target"], [51, 52])
        self.assertTrue(np.all(np.diff(doc["physical_times"]) > 0))

    def test_native_byte_ranges(self):
        g = ac.plan()["groups"]["test"][0]
        i = int(g.rsplit("-", 1)[1])
        for t in ac.EXTRA:
            url, start, length, total = ac.extra_range(g, t)
            self.assertTrue(url.endswith("chunk_13.hdf5"))
            self.assertEqual(start, ac.a.PRESSURE + (102 * i + t) * ac.a.FRAME)
            self.assertEqual(length, ac.a.FRAME)
            self.assertLess(start + length, total)
        with self.assertRaises(ValueError):
            ac.extra_range(g, 51)

    def test_target_isolation(self):
        g = ac.plan()["groups"]["test"][0]
        io = ac.a.io
        with TemporaryDirectory() as d:
            root = Path(d)
            def save(part, **kw):
                io.save(root / "private" / f"{g}.{part}.npz", io.pack(group=g, **kw))
            for t in ac.EXTRA:
                pressure = np.zeros((20, 20), dtype="<f4")
                pressure[0, 0] = t
                save(t, x=pressure, sha=io.digest(str(t).encode()), t=t)
            one = np.zeros((9, 1, 20, 20), dtype="<f4")
            one[:, 0, 0, 0] = np.arange(42, 51)
            save("p", x=one, y=np.ones((2, 100), dtype="<f4"),
                 overlap=io.digest(b"past"), sha=io.digest(b"pressure"))
            save("v", x=np.repeat(one, 2, axis=1), sha=io.digest(b"velocity"))
            seen = set()
            ac.assemble(root, None, "test", [g], seen)
            self.assertTrue(ac.a.check_existing(root, "test", [g]))
            with np.load(root / "test.npz", allow_pickle=False) as q:
                self.assertEqual(set(q.files), {"x", "group", "block"})
                self.assertEqual(q["x"].shape, (1, 13, 3, 20, 20))
                self.assertFalse(q["x"][:, :4, 1:].any())
                self.assertFalse(q["x"][:, :, :, 5:15, 5:15].any())
                self.assertEqual(q["x"][0, :, 0, 0, 0].tolist(), [*ac.EXTRA, *range(42, 51)])
            manifest = json.loads((root / "test.json").read_bytes())
            self.assertEqual(set(manifest["files"]), {"test.npz", "labels/test.npz"})
            with self.assertRaisesRegex(ValueError, "duplicate"):
                ac.assemble(root, None, "test", [g], seen)

    def test_initial_pressure_reuse(self):
        vectors = np.eye(3)[[0, 1, 0, 2, 2]]
        rows = [{"sha256": s} for s in ("a", "b", "a", "c", "d")]
        report = ac.initial_report(vectors, rows, 2)
        self.assertEqual(report["total_unique_raw"], 4)
        self.assertEqual(report["test_unique_raw"], 3)
        self.assertEqual(report["test_pairs_near"], 1)
        self.assertEqual(report["test_raw_shared"], 1)
        self.assertEqual(report["test_close_to_development"], 1)
