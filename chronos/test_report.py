"""Synthetic score files, unrelated to the physical evaluation data."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import report as r


ARMS = ("Op", "Static", "Time", "Ablate")
EXTERNAL = ("Static","Time")
SEEDS = (17,41,61,83,107,131,151,181)


def _fake(root, factor=1., reverse=False):
    scores = root/"scores"
    scores.mkdir(parents=True)
    for t, n in (("CFD",20),("Acoustic",10),("RB",8),("RBv",8)):
        if t.startswith("RB"):
            ids = [f"RB-test-rayleigh_benard_Rayleigh_1e{6+i%3}_Prandtl_1e-1-{i:03d}" for i in range(n)]
        else:
            ids = [f"{t}-{i}" for i in range(n)]
        order = np.arange(n)[::-1] if reverse else np.arange(n)
        for a in ARMS:
            for s in SEEDS:
                values = np.arange(1,n+1,dtype=float)
                if a=="Op":
                    values *= factor*{"CFD":.5,"Acoustic":.25,"RB":1.5,"RBv":5.}[t]
                if a=="Time":
                    values *= 1.2 if s!=17 else .8
                if a=="Ablate":
                    values *= .01
                meta = {"change":values[order]/2} if t!="RBv" else {}
                np.savez(scores/f"{t}.{a}.{s}.npz",group=np.array(ids)[order],
                         errors=values[order], core=2*values[order], **meta)


def _rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


class TestReport(unittest.TestCase):
    def test_summary_and_same_source_probe(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            _fake(root)
            folder = r.report(root,"Op",EXTERNAL,300)
            info = json.loads((folder/"audit.json").read_bytes())
            self.assertEqual(len(info["scores"]),128)
            self.assertEqual(set(info["macro_tasks"]["errors"]), set(r.FAMILIES))
            rows = _rows(folder/"summary.csv")
            self.assertEqual(len(rows),6)
            for row in rows:
                expected = .75 if row["comparison"]=="external" else 75.
                self.assertAlmostEqual(float(row["ratio"]),expected)
                self.assertEqual(row["stable"],str(expected<1.))
            rows = _rows(folder/"detail.csv")
            self.assertEqual(len(rows),22)
            for row in rows:
                if row["task"]=="RB":
                    self.assertEqual(row["blocks"],"3")
                if row["comparison"]=="external":
                    self.assertEqual(row["control"],"Static")
            fixed = _rows(folder/"fixed.csv")
            self.assertEqual(len(fixed),42)
            self.assertTrue(all(x["comparison"] in ARMS[1:] for x in fixed))
            with self.assertRaisesRegex(ValueError,"already exists"):
                r.report(root,"Op",EXTERNAL,100)

    def test_draw_identical_seed_replicates(self):
        ids = tuple(map(str,range(9)))
        x = np.random.default_rng(42).random((3,1,len(ids)))
        a,_ = r._draw("CFD",ids,x,200)
        b,_ = r._draw("CFD",ids,np.repeat(x,8,axis=1),200)
        for k in ("main","block","crossed"):
            np.testing.assert_allclose(a[k],b[k])

    def test_probe_only_has_no_macro(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            _fake(root)
            for path in (root/"scores").iterdir():
                if not path.name.startswith("RBv."):
                    path.unlink()
            folder = r.report(root,"Op",EXTERNAL,150)
            self.assertEqual(_rows(folder/"summary.csv"),[])
            self.assertEqual(len(_rows(folder/"detail.csv")),4)

    def test_block_resampling_and_reselection(self):
        ids = [f"RB-test-rayleigh_benard_Rayleigh_1e{6+i//3}_Prandtl_5-{i:03d}" for i in range(6)]
        x = np.array([[1]*6,[1]*3+[3]*3,[3]*3+[1]*3],dtype=float)
        sample,n = r._draw("RB",ids,np.repeat(x[:,None,:],8,axis=1),1200)
        self.assertEqual(n,2)
        ratio = r._contrast(sample,0,[1,2])
        self.assertEqual(ratio["point"],.5)
        self.assertEqual(set(np.round(ratio["block"],6)),{.5,1.})
        self.assertGreater(np.mean(ratio["block"]),np.mean(ratio["main"]))
        with self.assertRaisesRegex(ValueError,"Rayleigh"):
            r._blocks("RB", ["wrong"])

    def test_paired_reordered_and_changed(self):
        with TemporaryDirectory() as temp:
            one,three = Path(temp)/"one", Path(temp)/"three"
            _fake(one)
            _fake(three,.5,True)
            r.report(three,"Op",EXTERNAL,150)
            rows = r.compare(one,three,"Op",150)
            for row in rows:
                self.assertAlmostEqual(row["ratio"],.5)
                self.assertAlmostEqual(row["main_hi95"],.5)
                self.assertTrue(row["stable"])
            self.assertTrue((three/"report"/"paired_one.csv").exists())
            p = three/"scores"/"CFD.Op.17.npz"
            with np.load(p) as f:
                z = dict(f)
            np.savez(p,**dict(z,errors=z["errors"]+1.))
            with self.assertRaisesRegex(ValueError,"changed scores"):
                r.compare(one,three,"Op",150)

    def test_incomplete_duplicate_and_nonfinite(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            _fake(root)
            p = root/"scores"/"CFD.Op.17.npz"
            with np.load(p) as f:
                z = dict(f)
            for fields, msg in ((dict(group=z["group"][::-1]),"order"),
                                (dict(errors=z["errors"]*np.nan),"invalid"),
                                (dict(group=np.repeat("A",20)),"repeated")):
                np.savez(p,**dict(z,**fields))
                with self.assertRaisesRegex(ValueError,msg):
                    r.report(root,"Op",EXTERNAL,100)
            p.unlink()
            with self.assertRaisesRegex(ValueError,"incomplete"):
                r.report(root,"Op",EXTERNAL,100)
