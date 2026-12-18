"""Synthetic disjointness and archive integrity checks for H3."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from phase.test_confirm import _fixture
from . import fresh


class FreshData(unittest.TestCase):
    def test_acoustic_is_disjoint_and_valid_only(self):
        files = {"Acoustic-" + split + "-example": {"shape": [100, 102, 256, 256]}
                 for split in ("test", "train", "valid")}
        used = {f"Acoustic-valid-example-{i:03d}" for i in range(36)}
        groups = fresh._select("Acoustic", files, used)
        self.assertEqual(len(set(groups)), 64)
        self.assertTrue(used.isdisjoint(groups))
        self.assertTrue(all(g.startswith("Acoustic-valid-") for g in groups))
        self.assertEqual(groups, fresh._select("Acoustic", files, used))
        with self.assertRaisesRegex(ValueError, "insufficient disjoint"):
            fresh._select("Acoustic", files, used | {groups[0]})

    def test_full_chain(self):
        def fake(meta, group, folder, ref):
            return np.zeros((5, 20, 20), "f4"), np.zeros((2, 100), "f4"), "pin"

        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            args, used, prior = _fixture(root)
            with patch.object(fresh.old, "_plan", return_value=prior), patch.object(fresh.old, "_sample", fake):
                fresh.confirm.compile_task(*args, "CFD", workers=2)
                out = root / "third"
                fresh.compile_task(*args, out, "CFD", workers=2)
                second = args[-1]
                meta = json.loads((second / "CFD.source.json").read_bytes())
                used.update(fresh.old._groups(meta))
                with np.load(out / "CFD.test.npz", allow_pickle=False) as z:
                    self.assertTrue(used.isdisjoint(z["group"]))
                    self.assertEqual(len(set(z["group"])), 64)
                for split in ("train", "val"):
                    name = f"CFD.{split}.npz"
                    self.assertEqual((out / name).read_bytes(), (second / name).read_bytes())
                (second / "CFD.test.npz").write_bytes(b"tamper")
                with self.assertRaisesRegex(ValueError, "changed H2 test"):
                    fresh._plan(*args, "CFD")
