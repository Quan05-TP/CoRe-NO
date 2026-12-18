"""H4 replication fixtures. No benchmark downloads."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from phase.test_confirm import _fixture
from . import fresh, replicate


def _fake(meta, group, folder, reference):
    return np.zeros((5, 20, 20), "f4"), np.zeros((2, 100), "f4"), group


class Replication(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        args, self.used, prior = _fixture(root)
        self.args = (*args, root / "third")
        self.out = root / "fourth"
        for patcher in (patch.object(fresh.old, "_plan", return_value=prior),
                        patch.object(fresh.old, "_sample", _fake)):
            patcher.start()
            self.addCleanup(patcher.stop)
        with redirect_stdout(StringIO()):
            fresh.confirm.compile_task(*args, "CFD")
            fresh.compile_task(*self.args, "CFD")
        for folder in self.args[-2:]:
            self.used.update(fresh.old._groups(json.loads((folder / "CFD.source.json").read_bytes())))

    def test_replication(self):
        with redirect_stdout(StringIO()):
            for workers in (1, 3):
                replicate.compile_task(*self.args, self.out, "CFD", workers)
        doc = json.loads((self.out / "CFD.source.json").read_bytes())
        self.assertEqual(doc["holdout"], "H4")
        self.assertEqual(doc["excluded_trajectory_count"], len(self.used))
        self.assertEqual(doc["exclusions"][-1], fresh.panels.digest(self.args[-1] / "CFD.source.json"))
        with np.load(self.out / "CFD.test.npz", allow_pickle=False) as z:
            self.assertTrue(self.used.isdisjoint(z["group"]))
            self.assertEqual(len(set(z["group"])), 64)
        for split in ("train", "val"):
            name = f"CFD.{split}.npz"
            self.assertEqual((self.out / name).read_bytes(), (self.args[-1] / name).read_bytes())

    def test_prior_order(self):
        third = self.args[-1]
        file = third / "CFD.test.npz"
        with np.load(file, allow_pickle=False) as z:
            groups = z["group"][::-1]
        np.savez(file, group=groups)
        source = third / "CFD.source.json"
        doc = json.loads(source.read_bytes())
        doc["splits"]["test"]["sha256"] = fresh.panels.digest(file)
        source.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "changed H3 test order"):
            replicate._plan(*self.args, "CFD")
