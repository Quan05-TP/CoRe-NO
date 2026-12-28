"""Check acquisition in isolation from the held archives."""
import unittest
import numpy as np
import torch
from .geometry import ACTIVE, PAIRS
from .decision import Design, compile_design
from .source import pack, draw
from .utility import shared, expand_packet, Value


class Test(unittest.TestCase):
    def test_acquisition_identity(self):
        torch.set_num_threads(1)
        D=Design()
        for l in ACTIVE:
            obs,y,t=draw(l,12,8,6920)
            candidates=expand_packet(obs,t,l)
            for u in range(len(PAIRS)):
                a=torch.full((12,),u,dtype=torch.long)
                torch.testing.assert_close(candidates[:,u],pack(l,obs,y,t,a)[:,:77])
            common=shared(obs,t,l)
            other=obs.clone()
            other[:,:,23:]=torch.nan
            g,f,s,d=D(common)
            for v,w in zip((g,f,s,d),D(shared(other,t,l))):
                torch.testing.assert_close(v,w,atol=0.,rtol=0.)
            self.assertEqual((g.size(1),f.size(2)),(222,61))
            for k in ("Conditional","NoResidual","DirectValue"):
                pred,conf=Value(k)(g,f,s)
                self.assertTrue(torch.isfinite(pred+conf).all())

    def test_covariance(self):
        D=Design().double()
        l=ACTIVE[1]
        o,y,t=draw(l,24,3,55135)
        p=shared(o,t,l).double()
        *_,w,v=D.moments(p)
        full=w+v
        q,_=D.reductions(full)
        self.assertGreaterEqual(float(q.min()),-1.e-8)
        self.assertLessEqual(float((q-full[:,None].diagonal(dim1=2,dim2=3)[:,:,30:]).max()),1.e-6)
        selected=D.pick[19]
        for c in (0,1):
            a=full[c].numpy()
            u=selected.numpy()
            exact=np.diag(a[30:,u]@np.linalg.solve(a[np.ix_(u,u)],a[u,30:]))
            np.testing.assert_allclose(q[c,19].numpy(),exact,atol=.001,rtol=.012)

    def test_unknown_background(self):
        p,det,a,c=compile_design(ACTIVE[3])
        self.assertLess(float(np.abs(p.sum(1)).max()),1.e-7)
        self.assertLess(float(np.abs(a.sum(1)[:,30:]).max()),1.e-8)


if __name__=="__main__":unittest.main()
