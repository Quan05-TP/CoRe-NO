from pathlib import Path
import tempfile,unittest
import numpy as np
from .witness_score import (stats,compress,contrast,design,assess,analysis,results,regroup,
                            PANELS,UNITS,PRIMARY,GAPS,DEEP,TICKS,METHODS,NOMINEE)
from .metrics import loss
from .witness_plan import packets
from .archive import put,pack
from .cut_plan import SITES


class Test(unittest.TestCase):
    def test_interface(self):
        rng=np.random.default_rng(521)
        with tempfile.TemporaryDirectory()as name:
            p=Path(name)
            h=pack(p/"WavePublic.npz",x=rng.normal(size=(7,5,len(SITES))).astype("f"),
                   t=np.tile(np.arange(5),(7,1)),record=np.arange(7),unit=np.arange(7),scale=np.ones(7))
            put(p/"manifest.json",dict(Wave=dict(units=7,windows=7,public=h)))
            blocks=list(packets(p,"Wave"))
            self.assertEqual(len(blocks),12)
            self.assertTrue(all(x.shape==(7,84)and m.all()and m.shape==(7,75)for x,m in blocks))

    def test_reduce(self):
        rng=np.random.default_rng(167)
        y=rng.normal(size=(11,16))
        x=rng.normal(size=(len(PRIMARY),11,16))
        ids=np.arange(len(y))%3
        v=stats(y,x)
        z=compress(v,ids,3)
        for j,g in enumerate(GAPS):
            m=[l.gap==g for l in PRIMARY]
            for k in range(3):
                a=loss((x-y)[m][:,ids==k]).sum((0,1))[:2]
                np.testing.assert_allclose(a,z[k,j,:2])
                self.assertAlmostEqual(z[k,j,2]+z[k,j,3]-2*z[k,j,4],
                    (loss((x-y)[m][:,ids==k])[...,0]**2).sum())
        np.testing.assert_allclose(stats(y,x+3.)[...,0],v[...,0])
        np.testing.assert_array_equal(stats(y,x*0)[...,3:],0.)

    def test_cluster(self):
        x=np.arange(45).reshape(1,1,45,1)
        a=regroup(x,"Interface3D",False).ravel()
        b=regroup(x,"Interface3D",True).ravel()
        np.testing.assert_array_equal(a,90+np.arange(9)*5)
        np.testing.assert_array_equal(b,36+np.arange(5)*81)

    def test_reselection(self):
        x=np.ones((4,36,len(METHODS),2))
        x[:,:,METHODS.index(NOMINEE),:]=(.8,1.)
        x[:,0,METHODS.index("NoPrior"),:]=(.9,1.)
        x[:,0,METHODS.index("NoWitness"),:]=(1.,.7)
        x[:,1:3,METHODS.index("DeepONet"),0]=.77
        x[:,9:,METHODS.index("Zero"),0]=.74
        z=list(contrast(x,"fixed","gap14","row"))[4]
        self.assertEqual(z["panel"],"Macro")
        self.assertAlmostEqual(z["gain_pc"],100./9)
        self.assertAlmostEqual(z["ratio"],1./.7)
        self.assertEqual(z["wins"],6)
        self.assertLess(z["hi_pc"],0.)
        self.assertFalse(z["passed"])

    def test_all(self):
        with tempfile.TemporaryDirectory()as name:
            for t in TICKS:
                for p,n in zip(PANELS,UNITS):
                    if p=="Interface3D":n=45
                    x=np.ones((8,len(METHODS),n,3,5))
                    x[:,METHODS.index(NOMINEE),:,:,:2]=(.75,.92)
                    np.savez(Path(name)/(p+t+".npz"),cost=x)
            s,c=analysis(Path(name),reps=26)
            q=assess(c,True)
            self.assertTrue(q["joint"])
            self.assertFalse(assess(c,False)["passed"])
            self.assertTrue(all(z["rank"]==1 for z in s if z["method"]==NOMINEE))
            for z in c:
                if z["method"]==NOMINEE:
                    self.assertAlmostEqual(z["lo_pc"],25.)
                    if z["subset"]=="gap14":z["passed"]=False
            self.assertFalse(assess(c,True)["passed"])


if __name__=="__main__":unittest.main()
