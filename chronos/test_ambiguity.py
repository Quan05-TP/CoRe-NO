"""Synthetic-only tests of layout comparisons and finite-family bounds."""
import csv
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import ambiguity as a, panel


def _fixture(root, xfactor=1., yfactor=1.):
    rng = np.random.default_rng(105)
    root.mkdir()
    for split,n in (("train",24),("val",14),("test",7)):
        x = xfactor*rng.normal(size=(n,3,20,20))
        x[:,:,5:15,5:15]=0.
        y = yfactor*rng.normal(size=(n,100))
        g = np.array([f"{split}-{i}" for i in range(n)])
        np.savez(root/f"CFD.{split}.npz", x=x, y=y, group=g)


def _rows(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class Ambiguity(unittest.TestCase):
    def test_same_pair_becomes_separable(self):
        masks=a._masks(panel.indices)
        x=np.zeros((2,3,400))
        x[1,0,masks["three"]]=2.
        y=np.tile([0.,4.],(100,1)).T
        views=a._views(x,masks)
        pairs,bounds,changes=a._pairs("CFD",["a","b"],views,y,1.,1.)
        self.assertEqual(len(pairs),1)
        row=pairs[0]
        self.assertEqual(row["small_noise"],0.)
        self.assertEqual(row["one_noise"],0.)
        self.assertAlmostEqual(row["three_noise"],1/np.sqrt(3))
        self.assertEqual(row["per_frame_noise"],1.)
        self.assertEqual(row["lower_bound"],2.)
        mid=(y[0]+y[1])/2
        np.testing.assert_allclose(a._rms(y-mid),row["lower_bound"])
        sharp=[r for r in bounds if r["epsilon"]==0. and r["layout"]=="small"][0]
        self.assertEqual(sharp["lower_bound"],2.)
        for r in changes:
            if r["epsilon"]<=.5:
                self.assertEqual((r["separated"],r["newly_ambiguous"]),(1,0))

    def test_more_history_can_lose_spatial_information(self):
        masks=a._masks(panel.indices)
        x=np.zeros((2,3,400))
        extras=np.setdiff1d(masks["one"],masks["three"])
        x[1,-1,extras]=3.
        y=np.tile([0.,2.],(100,1)).T
        _,_,changes=a._pairs("RB",["a","b"],a._views(x,masks),y,1.,1.)
        for r in changes:
            if r["source"]=="one" and r["epsilon"]==0.:
                self.assertEqual(r["newly_ambiguous"],1)
            if r["source"]=="small" and r["target"]=="per_frame":
                self.assertEqual(r["newly_ambiguous"],0)

    def test_physical_units_and_audit(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            for i,factor in enumerate(((1.,1.),(5.,.5))):
                path=root/str(i)
                _fixture(path,*factor)
                out=root/("out"+str(i))
                audit=a.run(path,out,["CFD"])
                for name,pin in audit["files"].items():
                    self.assertEqual(hashlib.sha256((out/name).read_bytes()).hexdigest(),pin)
                self.assertEqual(len(_rows(out/"neighbors.csv")),3*7)
                self.assertEqual(len(_rows(out/"pairs.csv")),21)
                self.assertEqual(len(_rows(out/"uncertainty.csv")),6)
                self.assertEqual(len(_rows(out/"bounds.csv")),4*len(a.EPS))
            for name in ("bounds","pairs","changes"):
                left,right=[_rows(root/("out"+str(i))/(name+".csv")) for i in (0,1)]
                for r,s in zip(left,right):
                    for k in ("lower_bound_sigma","separated","newly_ambiguous","response_sigma"):
                        if k in r:
                            self.assertAlmostEqual(float(r[k]),float(s[k]))
                    if "lower_bound" in r:
                        self.assertAlmostEqual(float(r["lower_bound"])*.5,float(s["lower_bound"]))
                    if "three_noise" in r:
                        self.assertAlmostEqual(float(r["three_noise"])*5.,float(s["three_noise"]))
            with self.assertRaises(ValueError):
                a.run(root/"0",root/"out0",["CFD"])

    def test_ties_and_missing_calibration(self):
        x={k:np.zeros((3,1,25)) for k in a.LAYOUTS}
        labels=np.array([[0.],[1.],[2.]])
        ids=["A","B","C"]
        rows=a._neighbors("CFD",ids,ids,labels,x,x,labels,2)
        self.assertEqual(rows[0]["neighbor_count"],3)
        self.assertEqual(rows[0]["response_rms"],1.)
        self.assertTrue(all(not r["finite"] for r in a._uncertainty("CFD",rows,rows,1.)))

    def test_reject_duplicate_and_hidden_response(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)/"inputs"
            _fixture(path)
            p=path/"CFD.test.npz"
            with np.load(p) as data:
                d=dict(data)
            d["group"][0]="val-0"
            np.savez(p,**d)
            with self.assertRaisesRegex(ValueError,"overlapping"):
                a.run(path,path/"out",["CFD"])
            d["x"][0,1,6,6]=3.
            np.savez(p,**d)
            with self.assertRaisesRegex(ValueError,"invalid panel"):
                a.run(path,path/"out",["CFD"])
