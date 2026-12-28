import torch
import unittest
import numpy as np

from . import catalogue as c
from .measure import observe,decision_input,ordered_packet,machine_batches
from .geometry import ACTIVE
from .source import INDEX
from .kernel import predict
from .pilot import build
from .budget import configure


class Measure(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        configure()
        rng=np.random.default_rng(779)
        cls.t=np.cumsum(rng.uniform(.95,1.05,(16,11)),axis=1)
        cls.x=rng.normal(size=(16,11,122)).astype("f")

    def test_cells(self):
        ids=[]
        for js,x,m,h in machine_batches(self.x,self.t,"Planet",limit=55):
            ids.extend(js.tolist())
            self.assertEqual(x.shape,(len(h),84))
            self.assertTrue(np.isfinite(x).all())
            self.assertTrue((x[:,:75][~m]==0.).all())
            for i,j in enumerate(js):
                l,lag,k=c.CELLS[j]
                s=slice(i*16,(i+1)*16)
                self.assertTrue((h[s]==lag).all())
                self.assertTrue((m[s].sum(1)==(60 if k=="missing"else 75)).all())
                if k=="clean":
                    ref=self.x[:,np.asarray(l.times(lag))+10][:,:,c.indices(l)[list(l.ids())]]
                    np.testing.assert_array_equal(x[s,:75],ref.reshape(-1,75))
                    np.testing.assert_array_equal(x[s,75],INDEX[l,0])
        self.assertEqual(ids,list(range(99)))

    def test_pay(self):
        for l in ACTIVE:
            code=np.arange(len(self.t))%45
            a=decision_input(self.x,self.t,l)
            held=self.x.copy()
            held[:,:,c.indices(l)[23:]]=np.nan
            b=decision_input(held,self.t,l)
            np.testing.assert_array_equal(a,b)
            self.assertTrue(np.isfinite(b).all())
            data=ordered_packet(self.x,self.t,l,code)
            for j,v in enumerate(code):
                ref=self.x[j,np.asarray(l.times())+10][:,c.indices(l)[list(l.ids(v))]]
                np.testing.assert_array_equal(data.data[j,:75],ref.flatten())
            q=ordered_packet(self.x,self.t,l,code*0)
            i=c.CELLS.index((l,0,"clean"))
            np.testing.assert_array_equal(q.data,observe(self.x,self.t,i,"Euler").data)

    def test_unavailable(self):
        j=c.CELLS.index((ACTIVE[-1],0,"missing"))
        v=observe(self.x,self.t,j,"Interface")
        x=v.data.copy()
        x[:,:75][~v.mask]=1.e7
        y=predict(v.data,v.mask)
        other=predict(x,v.mask)
        for k in y:np.testing.assert_array_equal(y[k],other[k])
        with torch.no_grad():
            for kind in ["RelayEnergy","RelayPlain","Lift","Bridge","MaskedFNO","FLRONet",
                         "Senseiver","Position","SHRED"]:
                net=build(kind).eval()
                a,b,m=map(torch.as_tensor,(x,v.data,v.mask))
                torch.testing.assert_close(net(a,m),net(b,m),atol=0.,rtol=0.)


if __name__=="__main__":unittest.main()
