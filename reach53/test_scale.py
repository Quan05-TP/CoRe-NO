import tempfile,unittest
import numpy as np
from pathlib import Path
from .scale_score import (assess,analysis,regroup,by_group,describe,REFERENCES,UNITS,ARMS,
                          PANELS,METHODS,TICKS,NOMINEE)
from .scale_blind import extension
from .scale_data import COUNTS,WINDOWS,sources
from .witness_blind import roster,root
from .metrics import loss
from .pilot import build
from .wavelength import Wavelength
from . import center_plan


class Tests(unittest.TestCase):
    def test_arms(self):
        self.assertEqual(len(METHODS),78)
        self.assertEqual(len(REFERENCES["Prior70"]),70)
        self.assertEqual(len(REFERENCES["FullSet"]),77)
        e=extension("scale","center")
        neural,panels=roster(e)
        self.assertEqual(len(neural),72)
        self.assertEqual(panels,PANELS)
        for name in ARMS:self.assertIsInstance(build(name),Wavelength)
        for k,h in [("Wavelength","scale"),("PartitionFocus","center"),("DeepOdd","witness"),
                    ("FixedLoss","scale"),("Resolve","more"),("RelayPlain","base")]:
            self.assertEqual(root("witness","base","more",k,e),h)
        old=("center",center_plan)
        self.assertEqual(root("w","a","b","Partition",old),"center")

    def test_design(self):
        for k,n,u,w in zip(PANELS,COUNTS,UNITS,WINDOWS):
            if k=="Rolls":continue
            a=[(f,ids) for name,f,ids in sources() if name==k]
            self.assertEqual(n,sum(len(t[1])for t in a))
            self.assertEqual(len(a),1 if k=="Scatter"else u)
            self.assertEqual(n*(9 if k in ("Scatter","Active")else 5),w)
        d=np.arange(2*3*120*3*5).reshape(2,3,120,3,5)
        for mode,n in [(0,6),(1,20)]:
            a=regroup(d,"Reaction",mode)
            self.assertEqual(a.shape[2],n)
            np.testing.assert_array_equal(a.sum(2),d.sum(2))

    def test_sensitivity(self):
        rng=np.random.default_rng(54312)
        t=rng.normal(size=(3,5,120,3,5))
        a=by_group(t,np.arange(120)//20)
        np.testing.assert_allclose(a,regroup(t,"Reaction",False))
        b=by_group(t,np.arange(120)%4)
        np.testing.assert_allclose(b.sum(2),t.sum(2))
        with self.assertRaises(AssertionError):by_group(t,np.arange(120)%4+1)

    def test_details(self):
        rng=np.random.default_rng(44312)
        y=rng.normal(size=(35,16))
        v=rng.normal(size=(12,35,16))
        layout=np.arange(12)>7
        keep=np.arange(35)%2==1
        a,=describe(y,v,[(1,14,layout,keep)])
        errors=loss(v-y)[layout][:,keep].sum((0,1))
        np.testing.assert_allclose(a[:2],errors[:2])
        np.testing.assert_allclose(a[3:5],4*loss(y)[keep].sum(0)[:2])
        self.assertLess(a[7],a[6])
        self.assertLessEqual(a[-1]**2,a[-2]*a[-3]+1.e-12)

    def test_compare(self):
        with tempfile.TemporaryDirectory()as home:
            p=Path(home)
            for name,n in zip(PANELS,UNITS):
                groups={}
                if name in ("Active","Reaction"):
                    u=n
                    n=120 if name=="Reaction" else 24
                    groups["file_id"]=np.arange(n)*u//n
                    groups["init_id"]=np.arange(n)%(100 if name=="Reaction" else 4)
                cost=np.ones((8,len(METHODS),n,3,5))
                cost[:,METHODS.index(NOMINEE),:,:,:2]=(.75,.95)
                for t in TICKS:np.savez(p/(name+t+".npz"),cost=cost,**groups)
            scores,d,other=analysis(p,reps=21)
            self.assertEqual(len(other)*2,len(d))
            self.assertEqual({r["cluster"]for r in other},{"initial"})
            self.assertTrue(assess(d,True)["passed"])
            self.assertFalse(assess(d,False)["passed"])
            self.assertEqual(len(scores),2*(5*4+2)*78)
            for r in d:
                if r["reference"]=="FullSet"and r["panel"]=="Macro" and r["cluster"]=="row":
                    r["passed"]=False
            out=assess(d,True)
            self.assertFalse(out["passed"])
            self.assertTrue(out["prior"]["passed"])
            self.assertFalse(out["all_methods"]["passed"])
            self.assertTrue(out["mechanism"])
            for r in d:
                if r["reference"]=="NoContrast":r["lo_pc"]=0.
            self.assertFalse(assess(d,True)["mechanism"])
