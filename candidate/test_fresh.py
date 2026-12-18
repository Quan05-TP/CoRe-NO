"""Synthetic trajectory and byte-range leakage tests. No external data."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from phase.test_confirm import _fixture
from latent import fifth, fresh as h3, replicate
from latent.test_replicate import _fake
from . import fresh


class Sixth(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        args, self.used, prior = _fixture(root)
        self.roots = (*args, root/"third", root/"fourth", root/"fifth")
        self.output = root/"sixth"
        for p in (patch.object(fresh.old, "_plan", return_value=prior),
                  patch.object(fresh.old, "_range",
                               lambda m, g: ("CFD", 10*int(g.split("-")[-1]), 10, 100000, (1,1))),
                  patch.object(fresh.old, "_sample", _fake)):
            p.start()
            self.addCleanup(p.stop)
        with redirect_stdout(StringIO()):
            h3.confirm.compile_task(*args, "CFD")
            h3.compile_task(*self.roots[:-2], "CFD")
            replicate.compile_task(*self.roots[:-1], "CFD")
            fifth.compile_task(*self.roots, "CFD")
        for folder in self.roots[-4:]:
            self.used.update(fresh.old._groups(json.loads((folder/"CFD.source.json").read_bytes())))

    def test_same_development_and_new_groups(self):
        with redirect_stdout(StringIO()):
            for workers in (1, 3):
                fresh.compile_task(self.roots, self.output, "CFD", workers)
        m = json.loads((self.output/"CFD.source.json").read_bytes())
        self.assertEqual(m["holdout"], "H6")
        self.assertEqual(len(self.used), m["excluded_trajectory_count"])
        self.assertEqual(m["exclusions"][-1], fresh.panels.digest(self.roots[-1]/"CFD.source.json"))
        for name in ("CFD.train.npz","CFD.val.npz"):
            self.assertEqual((self.output/name).read_bytes(), (self.roots[3]/name).read_bytes())
        with np.load(self.output/"CFD.test.npz", allow_pickle=False) as z:
            self.assertEqual(len(set(z["group"])), 64)
            self.assertTrue(self.used.isdisjoint(z["group"]))

    def test_archive_damage(self):
        path = self.roots[-1]/"CFD.test.npz"
        path.write_bytes(path.read_bytes()+b"altered")
        with self.assertRaisesRegex(ValueError, "changed H5 archive"):
            fresh._plan(self.roots, "CFD")

    def test_reused_range(self):
        old = json.loads((self.roots[-1]/"CFD.source.json").read_bytes())
        repeated = next(iter(old["splits"]["test"]["ranges"].values()))
        seen = []
        def duplicate(meta, group, folder, reference):
            seen.append(group)
            return _fake(meta, repeated if len(seen) == 1 else group, folder, reference)
        with redirect_stdout(StringIO()), patch.object(fresh.old, "_sample", duplicate):
            with self.assertRaisesRegex(ValueError, "duplicate raw range"):
                fresh.compile_task(self.roots, self.output, "CFD", workers=1)

    def test_legacy_pin_formats(self):
        self.assertEqual(set(fresh._pins({"a":{"obs":["x","y"],"truth":"z"},"b":None})),{"x","y","z"})

    def test_different_ids_same_bytes_rejected(self):
        with patch.object(fresh.old, "_range", return_value=("CFD",0,10,20,(1,1))):
            with self.assertRaisesRegex(ValueError, "overlapping"):
                fresh.disjoint_ranges({"files":{"CFD":{}}}, ["CFD-00000"], {"CFD-00001"})
