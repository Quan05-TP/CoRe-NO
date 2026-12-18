"""Use only tiny, locally generated two-lead archives."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import review as r


def _rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


class TestReview(unittest.TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.raw = Path(d.name)/"raw"
        self.root = Path(d.name)/"root"
        self.raw.mkdir()
        self.pred = self.root/"pred"
        self.pred.mkdir(parents=True)
        tasks, arms = ["CFD","RB"], ["Wave","Alt","C1","C2"]
        self.inputs = self.raw,self.root,tasks,arms
        for t in tasks:
            g = [f"Rayleigh_1e{6+i//3}_Prandtl_2-{i:03d}" if t=="RB" else f"t{i}"
                 for i in range(6)]
            y = np.zeros((6,2,100),"f4")
            y[:,1] = 4
            name = self.raw/f"{t}.test.npz"
            np.savez(name,x=np.zeros((6,5,20,20),"f4"),y=y,group=g)
            if t=="RB":
                part = dict(count=6,sha256=r._sha(name.read_bytes()))
                (self.raw/"RB.source.json").write_text(json.dumps(dict(task=t,splits=dict(test=part))))
            error = np.ones_like(y)
            error[:,:,0:10] = 2
            error[:,1] *= 3
            for a,scale in zip(arms,([1]*6, [2]*6, [1]*3+[3]*3, [3]*3+[1]*3)):
                p = y + error*np.asarray(scale,"f4")[:,None,None]
                for s in range(8):
                    np.savez(self.pred/f"{t}.{a}.{s}.npz", pred=p)

    def test_metrics(self):
        pin = r.freeze(*self.inputs)
        self.assertEqual(pin,r.freeze(*self.inputs))
        result = r.score(*self.inputs,r.SEEDS,pin)
        self.assertEqual(result["predictions"],64)
        file = self.root/"scores"/"RB.Wave.0.npz"
        with np.load(file) as p:
            self.assertEqual(set(p.files),set(r.METRICS)|{"group"})
            expected = dict(errors=6.5,core=5,lead1=1.3,lead2=11.7,shape=.45,change=5.2)
            for k,v in expected.items():
                np.testing.assert_allclose(p[k],np.sqrt(v))
        file.unlink()
        self.assertEqual(result,r.score(*self.inputs,r.SEEDS,pin))
        self.assertTrue(file.exists())
        file.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError,"conflicting receipt"):
            r.score(*self.inputs,r.SEEDS,pin)

    def test_multiple_primaries_and_control_reselection(self):
        pin = r.freeze(*self.inputs)
        result = r.review(*self.inputs,primary=["Wave","Alt"],external=["C1","C2"],
                          digest=pin,draws=500)
        self.assertEqual(result["Wave"],self.root/"report"/"Wave")
        self.assertEqual(set(result),{"Wave","Alt"})
        dest = result["Wave"]
        info = json.loads((dest/"audit.json").read_bytes())
        self.assertEqual(info["unique_predictions"]["RB"]["Wave"],1)
        self.assertEqual(info["seal"],pin)
        rows = _rows(dest/"summary.csv")
        self.assertEqual(len(rows),2*len(r.METRICS))
        for row in rows:
            self.assertAlmostEqual(float(row["ratio"]),.5)
        detail = _rows(dest/"detail.csv")
        rb = next(q for q in detail if q["task"]=="RB" and q["comparison"]=="external")
        self.assertEqual(rb["blocks"],"2")
        self.assertEqual(rb["trajectories"],"6")
        self.assertEqual(float(rb["block_hi95"]),1.)
        self.assertEqual(rb["stable"],"False")
        self.assertEqual(_rows(result["Alt"]/"summary.csv")[0]["ratio"],"1.0")
        self.assertEqual(r.review(*self.inputs,external=["C1","C2"],draws=500,
                                  digest=pin)["Wave"],dest)

    def test_incomplete_or_invalid_never_opens_targets(self):
        path = self.pred/"CFD.Wave.4.npz"
        with patch.object(r,"_sources",side_effect=AssertionError("premature source")):
            for v in (np.zeros((6,100),"f4"), np.zeros((6,2,100)),
                      np.full((6,2,100),np.nan,"f4"), np.zeros((5,2,100),"f4")):
                np.savez(path,pred=v)
                with self.assertRaisesRegex(ValueError,"invalid forecast"):
                    r.freeze(*self.inputs)
            np.savez(path,pred=np.zeros((6,2,100),"f4"),y=1.)
            with self.assertRaisesRegex(ValueError,"only pred"):
                r.freeze(*self.inputs)
            path.unlink()
            with self.assertRaisesRegex(ValueError,"inventory"):
                r.freeze(*self.inputs)
        self.assertFalse((self.root/"seal.json").exists())

    def test_changed_forecast_or_target(self):
        with patch.object(r,"_targets",side_effect=AssertionError("premature targets")):
            pin = r.freeze(*self.inputs)
            with self.assertRaisesRegex(ValueError,"untrusted seal"):
                r.review(*self.inputs,digest="0"*64)
            for f in (self.raw/"CFD.test.npz", self.pred/"RB.Wave.0.npz"):
                raw = f.read_bytes()
                f.write_bytes(raw+b" ")
                with self.assertRaisesRegex(ValueError,"changed after sealing"):
                    r.review(*self.inputs,digest=pin)
                f.write_bytes(raw)
        name = self.raw/"RB.test.npz"
        name.write_bytes(name.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"changed test source"):
            r.review(*self.inputs,digest=pin)
        self.assertFalse((self.root/"scored.json").exists())

    def test_zero_control(self):
        for s in r.SEEDS:
            np.savez(self.pred/f"CFD.C1.{s}.npz",pred=np.zeros((6,2,100),"f4"))
        dest = r.review(*self.inputs,draws=100)["Wave"]
        rows = _rows(dest/"summary.csv")
        self.assertTrue(all(row["defined"]=="False" and row["ratio"]==""
                            for row in rows if row["metric"]=="shape"))
        self.assertTrue(all(row["defined"]=="True" for row in rows if row["metric"]=="errors"))


if __name__ == "__main__":
    unittest.main()
