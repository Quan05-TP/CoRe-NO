"""Synthetic disjointness checks for H5."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from phase.test_confirm import _fixture
from . import fifth, fresh, replicate
from .test_replicate import _fake


class Fifth(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        args, self.used, prior = _fixture(root)
        self.args = (*args, root / "third", root / "fourth")
        self.out = root / "fifth"
        for patcher in (patch.object(fresh.old, "_plan", return_value=prior),
                        patch.object(fresh.old, "_sample", _fake)):
            patcher.start()
            self.addCleanup(patcher.stop)
        with redirect_stdout(StringIO()):
            fresh.confirm.compile_task(*args, "CFD")
            fresh.compile_task(*self.args[:-1], "CFD")
            replicate.compile_task(*self.args, "CFD")
        for folder in self.args[-3:]:
            self.used.update(fresh.old._groups(json.loads((folder / "CFD.source.json").read_bytes())))

    def test_unseen_and_repeatable(self):
        with redirect_stdout(StringIO()):
            for workers in (1, 3):
                fifth.compile_task(*self.args, self.out, "CFD", workers)
        doc = json.loads((self.out / "CFD.source.json").read_bytes())
        self.assertEqual(doc["holdout"], "H5")
        self.assertEqual(doc["excluded_trajectory_count"], len(self.used))
        self.assertEqual(doc["exclusions"][-1], fresh.panels.digest(self.args[-1] / "CFD.source.json"))
        with np.load(self.out / "CFD.test.npz", allow_pickle=False) as z:
            self.assertTrue(self.used.isdisjoint(z["group"]))
            self.assertEqual(len(set(z["group"])), 64)

    def test_h4_protocol_rejected_if_modified(self):
        source = self.args[-1] / "CFD.source.json"
        doc = json.loads(source.read_bytes())
        doc["holdout"] = "H3"
        source.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "changed H4 protocol"):
            fifth._plan(*self.args, "CFD")

    def test_reused_raw_range_rejected(self):
        old = next(iter(self.used))
        def replay(meta, group, folder, ref):
            return _fake(meta, old, folder, ref)
        with patch.object(fresh.old, "_sample", replay), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "duplicate raw range"):
                fifth.compile_task(*self.args, self.out, "CFD")
