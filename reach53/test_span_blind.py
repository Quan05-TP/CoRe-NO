import unittest
import numpy as np
import torch
from .span_blind import (LAYOUTS,SELECTORS,READERS,Selector,Readout,orders,predict,context,configure,INDEX)
from .span_data import windows,GRIDS,centers
from .geometry import CORE


class BlindSpan(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5649)
        configure()

    def test_geometry(self):
        for name,(nx,ny) in GRIDS.items():
            target=np.arange(nx*ny).reshape(nx,ny)
            wave=np.arange(7)[:,None,None]*target
            times=np.arange(7.)
            tested=list(windows(name,wave,times))
            self.assertEqual(len(tested),6*len(list(centers(name))))
            for j,(p,k,r,v,t,y) in enumerate(tested):
                _,center=list(centers(name))[j//6]
                core=np.asarray(CORE)*p+center
                xy=LAYOUTS[k].xy()*p+center
                np.testing.assert_array_equal(y,target[core[:,0],core[:,1]])
                np.testing.assert_array_equal(v[0],4*target[xy[:,0],xy[:,1]])
                np.testing.assert_array_equal(r[-1],6*target[xy[:,0],xy[:,1]])
                self.assertFalse(set(map(tuple,xy)) & set(map(tuple,core)))

    def public(self,n=35):
        a=np.arange(n)
        return dict(pitch=a%2,record=a,unit=a,layout=a%6,
                    recent=np.random.default_rng(118).normal(size=(n,2,25)),
                    clock=np.broadcast_to([0.,1.,2.,3.,4.,5.,6.],(n,7)))

    @torch.no_grad()
    def test_price(self):
        d=self.public()
        x=context(d,"cpu")
        with self.assertRaises(AssertionError):context(dict(**d,secret=d["recent"]),"cpu")
        d.update(record=d["record"]+88,pitch=d["pitch"]+470,unit=d["unit"]+44)
        self.assertTrue(torch.equal(context(d,"cpu"),x))
        default={INDEX[l,0]:3 for l in LAYOUTS}
        nets={k:Selector(k).eval()for k in SELECTORS}
        ids,_=orders(x,nets,default)
        self.assertTrue((ids[:,-1]==3).all())
        v=torch.randn(len(x),5,25)
        rows=torch.arange(len(x))
        for k in READERS:
            net=Readout(k).eval()
            out,_,_=predict(net,x,v,ids)
            change=v+220.
            change[rows,ids[:,0]]=v[rows,ids[:,0]]
            alt,_,_=predict(net,x,change,ids)
            torch.testing.assert_close(out[rows,ids[:,0]],alt[rows,ids[:,0]],rtol=0.,atol=0.)
            if k=="Recent":torch.testing.assert_close(out,alt,rtol=0.,atol=0.)

    def test_clock(self):
        x=self.public()
        x["clock"]=x["clock"]+5.e8
        torch.testing.assert_close(context(x,"cpu"),context(self.public(),"cpu"))
        x["clock"][:,3]=x["clock"][:,2]
        with self.assertRaises(AssertionError):context(x,"cpu")
