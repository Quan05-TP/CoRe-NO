import unittest
import numpy as np
import torch
from .cut_plan import SITES,PRIMARY,packet,visible,PANELS,HISTORICAL
from .cut_score import effect,weights,ratio,cluster,resample,cells,ALL,describe,verdict
from .cut_fit import NOMINEE,Masked
from .clocks import encode
from .source import INDEX
from .geometry import CORE


class TestOutage(unittest.TestCase):
    def test_masks(self):
        self.assertFalse(set(SITES)&set(CORE))
        t=np.tile(np.arange(11.)**1.1,(33,1))
        x=np.random.default_rng(354).normal(size=(33,5,len(SITES))).astype("f")
        for j,l in enumerate(PRIMARY):
            y,v=packet(x,t[:,-5:],"clean","Gas",j)
            obs=x[:,np.array(l.times())+4][:,:,[SITES.index(tuple(p))for p in l.xy()]]
            actual=encode(obs.reshape(33,75),INDEX[l,0],t,l,0)
            self.assertTrue(np.array_equal(y,actual))
            for mode in ("outage","side"):
                h,o=packet(x,t[:,-5:],mode,"Gas",j)
                self.assertTrue((o.sum(1)==60).all())
                self.assertTrue(np.array_equal(h[:,75:],y[:,75:]))
                self.assertTrue(np.array_equal(h[:,:75],y[:,:75]*o))
                self.assertTrue((o.reshape(33,3,-1)==o[:,:25,None].transpose(0,2,1)).all())
                if mode=="side":
                    self.assertTrue((np.diff(np.where(~o[:,:25])[1].reshape(33,5),axis=1)==1).all())
                else:self.assertLessEqual(len(np.unique(o,axis=0)),16)

    def test_aggregate(self):
        e=np.random.default_rng(11).normal(size=(3,12,12,16))
        units=np.repeat([4,7],6)
        pitch=np.tile([1,3,6],4)
        ix,p,f=cluster(units,pitch)
        self.assertTrue(np.array_equal(ix,[4,7]))
        v=f(e)
        self.assertEqual(v.shape,(2,3,3,3,2))
        target=np.linalg.norm(e-e.mean(-1,keepdims=True),axis=-1)*.25
        self.assertAlmostEqual(v[...,0].sum(),target.sum())
        self.assertAlmostEqual(v[1,2,2,2,0],target[2,8:,[8,11]].sum())
        b=np.broadcast_to(v[:,:,:,:,None],(2,3,3,3,len(ALL),2))
        z=np.stack([b]*8)
        for cond,group,y in cells(z,p):
            self.assertEqual(y.shape,(8,2,len(ALL),2))
            if cond=="side"and group=="gap14scale6":
                self.assertAlmostEqual(y[0,1,0,0],v[1,2,2,2,0])

    def test_bootstrap(self):
        rng=np.random.default_rng(8293)
        w,draw=weights(count=231)
        u=draw(6)
        x=rng.random((8,6,len(ALL),2))
        ref=np.stack([ratio((a[:,None,None,None]*b[None,:,None,None]*x).sum((0,1)))for a,b in zip(w,u)])
        np.testing.assert_allclose(ref,resample(x,w,u),atol=1.e-11)

    def test_reselection(self):
        p=np.ones((5,len(ALL),2))
        j=ALL.index(NOMINEE)
        p[:,j,0]=.90
        k=ALL.index("NoProduct")
        m=ALL.index("Senseiver")
        p[:,k,0]=.95
        p[-1,j,0]=3.
        seed=np.repeat(p[:,None],8,axis=1)
        z=seed.copy()
        z[:,::2,m,0]=.75
        z[:,::2,m,1]=.8
        c=list(effect(NOMINEE,"full",p,seed,z,("NoProduct","Senseiver")))
        self.assertEqual(len(c),6)
        self.assertEqual(c[-1]["wins"],8)
        self.assertAlmostEqual(c[-1]["lo_pc"],-20.)
        self.assertAlmostEqual(c[-1]["upper"],1.25)
        self.assertEqual(c[-1]["rivals"]," ".join(["NoProduct"]*4))
        self.assertFalse(c[-1]["passed"])
        e=[dict(**r,tick=t,condition="outage",subset="all")for r in c for t in ("fixed","time")]
        self.assertFalse(verdict(e,"all",True)["criteria"])
        self.assertEqual(verdict(e,"all",True)["positive"],list(PANELS[:4]))


if __name__=="__main__":unittest.main()
