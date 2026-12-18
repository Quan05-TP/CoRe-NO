"""Synthetic single-device worker and recovery tests."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import runner


def _fixture(tmp):
    public = Path(tmp)/"public"
    root = Path(tmp)/"root"
    public.mkdir()
    rng = np.random.default_rng(1053)
    for t in runner.TASKS:
        for s,n in (("train",13),("val",5),("test",6)):
            x = rng.normal(size=(n,3,20,20)).astype("f4")
            x[:,:,5:15,5:15] = 0.
            kw = dict(x=x)
            if s!="test":
                kw["y"] = rng.normal(size=(n,100)).astype("f4")
            np.savez(public/f"{t}.{s}.npz",**kw)
    args = [str(public),str(root),"--device","cpu","--steps","9","--batch","4",
            "--layouts","small","--arms","MLP","--tasks","CFD","--seeds","0"]
    return public,root,args


class RunnerChecks(unittest.TestCase):
    def test_layouts_seeds_and_input_selection(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            public,root,args = _fixture(tmp)
            for name in ("CFD.train","CFD.val","RB.test","Acoustic.test"):
                (public/(name+".npz")).unlink()
            runner.main(args+["--tasks","CFD","RBv","--slots","2","--slot","1",
                              "--seeds","0","1","2","3","--layouts","three","one","small"])
            for layout in runner.panel.LAYOUTS:
                dest = root/layout
                keys = {f"{t}.MLP.{s}" for s in (1,3) for t in ("CFD","RBv")}
                self.assertEqual({p.stem for p in (dest/"pred").glob("*.npz")},keys)
                for k in keys:
                    with np.load(dest/"pred"/(k+".npz"),allow_pickle=False) as data:
                        self.assertEqual(data.files,["pred"])
                        self.assertEqual(data["pred"].shape,(6,100))
                        self.assertEqual(data["pred"].dtype,np.dtype("float32"))
                    r = json.loads((dest/"timing"/(k+".json")).read_bytes())
                    self.assertEqual(len(r["validation"]),8)
                    self.assertEqual(r["skip"],k.startswith("CFD"))
                    self.assertEqual(r["train"],26 if k.startswith("CFD") else 13)
                    self.assertEqual(r["readings"],25 if layout=="small" else 75)
                    self.assertFalse(r["graph_used"])

    def test_recovery_and_tamper(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            public,root,args = _fixture(tmp)
            runner.main(args)
            p = root/"small/pred/CFD.MLP.0.npz"
            orig = p.read_bytes()
            p.unlink()
            with patch.object(runner,"_fit",side_effect=AssertionError):
                runner.main(args)
            self.assertEqual(orig,p.read_bytes())
            p.write_bytes(orig+b"corrupt")
            with self.assertRaisesRegex(ValueError,"changed fit"):
                runner.main(args)

    def test_reject_changed_contract(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            public,root,args = _fixture(tmp)
            runner.main(args)
            for opt in ("--steps","--batch"):
                with self.assertRaisesRegex(ValueError,"incompatible run"):
                    runner.main(args+[opt,"16"])
            (public/"RB.val.npz").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError,"incompatible run"):
                runner.main(args)

    def test_reject_hidden_labels(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            public,root,args = _fixture(tmp)
            path = public/"CFD.test.npz"
            with np.load(path) as d:
                x = d["x"]
            np.savez(path,x=x,y=np.ones((len(x),100)))
            with self.assertRaisesRegex(ValueError,"label-free"):
                runner.main(args)
