import unittest
import tempfile
import numpy as np
from pathlib import Path

from .reduce import (p,DETERMINISTIC,ACTIVE_COMPARE,MAIN,MATCHED,loss,units,price,
                     summarize,calibration,action_summary,save,read)


class Reduced(unittest.TestCase):
    def setUp(self):
        self.r=np.random.default_rng(361)
        self.y=self.r.normal(size=(40,16))
        self.y[3]=3.
        self.y[9]=0.
        self.idx=np.zeros((len(self.y),5),int)
        self.idx[:,1]=np.arange(len(self.y))
        self.idx[:,2]=np.repeat([1,3,6],[10,10,20])
        self.pred={m:self.r.normal(size=(99,len(self.y),16)).astype("f")for m in p.ALL}
        self.pred["Zero"].fill(0.)

    def test_payoff(self):
        a=self.r.random((6,45,40,3))
        actions=self.r.integers(45,size=(10,6,40),dtype="u1")
        matched=np.zeros_like(actions)
        actions[0]=0
        out=price(a,actions,matched,self.idx[:,1],40)
        np.testing.assert_allclose(out[ACTIVE_COMPARE.index("Uniform")],a.mean(1))
        np.testing.assert_allclose(out[ACTIVE_COMPARE.index("Hindsight")],a.min(1))
        np.testing.assert_allclose(out[ACTIVE_COMPARE.index("ReaderFixed")],a[:,0])
        k=DETERMINISTIC.index("Paired")
        np.testing.assert_allclose(out[ACTIVE_COMPARE.index("Paired"),4,15],a[4,actions[k,4,15],15])

    def test_metrics(self):
        v=summarize(self.y,self.idx,"Planet",self.pred)
        self.assertEqual(v["counts"].tolist(),[40,38,2,1])
        m=p.ALL.index("RelayPlain")
        y=self.y
        errors=self.pred["RelayPlain"][list(MAIN)]-y
        np.testing.assert_allclose(v["unit"][m,0].sum(0),loss(errors).sum((0,1)))
        np.testing.assert_allclose(v["unit"][m,1].sum(0),v["pitch"][m,3].sum(0))
        np.testing.assert_allclose(v["cell"][m,list(MAIN)].sum(0),v["pitch"][m,0].sum(0))
        np.testing.assert_allclose(v["moments"][m,0,3:,3],loss(errors).sum((0,1))[:2])
        risks={k:np.zeros((12,40,3,3))for k in ("RelayPlain","Resolve")}
        v.update(calibration(y,self.pred,risks))
        v["selective"][0,1,1,1,4]=np.nan
        with tempfile.TemporaryDirectory()as d:
            out=Path(d)/"a.npz"
            save(out,v,"proof","ref")
            new=read(out,"proof")
            for k,a in v.items():np.testing.assert_equal(a,new[k])
            with self.assertRaises(AssertionError):read(out,"other")

    def test_order(self):
        x={m:np.zeros((10,6,40),dtype="u1")for m in p.READERS}
        v={m:self.r.normal(size=(6,45,40,16))for m in p.READERS}
        for m in p.READERS:v[m][:,0]=self.pred[m][MATCHED]
        a=action_summary(self.y,self.idx,"Planet",self.pred,x,v)
        k=ACTIVE_COMPARE.index("Original")
        for i,m in enumerate(p.READERS):
            e=loss(self.pred[m][MATCHED]-self.y)
            np.testing.assert_allclose(a["action"][i,i,k],e)
        v[p.READERS[0]][2,0,10,11]+=1.
        with self.assertRaises(ValueError):action_summary(self.y,self.idx,"Planet",self.pred,x,v)


if __name__=="__main__":unittest.main()
