import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch

from .predict import (packaged,fields,store,already,verified,get,MAIN,RISK,
                      multiplier)
from .acquire import choose,DETERMINISTIC
from .geometry import ACTIVE
from .measure import observe,decision_input,ordered_packet
from .catalogue import indices
from .actions import Paired,POLICY
from .pilot import build


class TestPrediction(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3751)
        a=np.random.default_rng(50387)
        self.x=a.standard_normal((3,11,122)).astype("f")
        self.t=np.cumsum(a.uniform(.97,1.02,(3,11)),axis=1)
        self.panel="Planet"

    def test_mask_and_leads(self):
        batches=packaged(self.x,self.t,self.panel,"cpu")
        for method in RISK+("Lift",):
            net=build(method).eval()
            mult=None
            if method in RISK:
                data=torch.cat([batches[0][1][:100,:77],torch.randn(100,48)],1)
                mult=multiplier(net,data)
                self.assertEqual(len(mult),3)
            out,seconds=fields(net,batches,len(self.x),"cpu",mult)
            self.assertGreater(seconds,0.)
            if mult is not None:
                self.assertEqual(out["risks"].shape,(len(MAIN),3,3,3))
                self.assertTrue((out["risks"][...,2]>0.).all())
            self.assertTrue(np.isfinite(out["pred"]).all())
            for j in (0,1,2,33,75,98):
                q=observe(self.x,self.t,j,self.panel)
                with torch.no_grad():
                    y=net(torch.from_numpy(q.data),torch.from_numpy(q.mask))[:,q.lead]
                np.testing.assert_allclose(out["pred"][j],y.numpy(),rtol=2.e-4,atol=3.e-5)

    def test_oracle_barrier(self):
        bank={k:Paired(k).eval()for k in POLICY}
        def fixture(x):
            # Deterministic feature producer receives only a common trace.
            assert x.shape==(len(self.x),71)
            return (torch.zeros(len(x),222),torch.zeros(len(x),45,61),
                    torch.zeros(len(x),45),torch.ones(len(x),45))
        x,t=self.x,self.t
        for i,layout in enumerate(ACTIVE):
            other=x.copy()
            other[:,:,indices(layout)[23:]]+=11.
            a=decision_input(x,t,layout)
            b=decision_input(other,t,layout)
            np.testing.assert_equal(a,b)
            y,_=choose(a,bank,torch.arange(6),fixture,"cpu")
            z,_=choose(b,bank,torch.arange(6),fixture,"cpu")
            np.testing.assert_array_equal(y,z)
            self.assertTrue((z[DETERMINISTIC.index("Fixed")]==i).all())
            act=z[DETERMINISTIC.index("Paired")]
            paid=ordered_packet(x,t,layout,act)
            after=ordered_packet(other,t,layout,act)
            self.assertTrue((np.sum(paid.data!=after.data,axis=1)==6).all())

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA graph test")
    def test_replay(self):
        from .graph import Forward
        packs=packaged(self.x,self.t,self.panel,"cuda")
        for method in ("Lift","RelayPlain","Resolve","FLRONet"):
            net=build(method).to("cuda").eval()
            tape=Forward(net,method in RISK)
            m=[1.,1.,1.]if method in RISK else None
            orig,_=fields(net,packs,len(self.x),"cuda",m)
            replay,_=fields(tape,packs,len(self.x),"cuda",m)
            for k in orig:
                np.testing.assert_allclose(orig[k],replay[k],rtol=1.e-5,atol=1.e-6)
            del tape,net

    def test_integrity(self):
        with TemporaryDirectory()as d:
            m=Path(d)/"result.json"
            store(m,"toy",dict(output=self.x))
            self.assertTrue(already(m,"toy"))
            with self.assertRaises(ValueError):already(m,"changed")
            record=get(m)["values"]["output"]
            np.testing.assert_equal(verified(m.parent,record,None),self.x)
            (m.parent/record["file"]).write_bytes(b"bad")
            with self.assertRaises(ValueError):already(m,"toy")


if __name__=="__main__":unittest.main()
