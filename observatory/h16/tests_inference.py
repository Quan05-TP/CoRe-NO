"""Synthetic replay tests without reading either held-out cohort."""
import unittest,torch,numpy as np
from observatory.h15 import formal,modalcheck,reader,operator as op
from . import blind_protocol as B,decision,predict,supply,packet,nominate,development

class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(872303)
    def test_schedule(self):
        self.assertEqual(len(B.MAIN),30)
        self.assertEqual(len(development.DEV),17)
        self.assertEqual(len(set(B.MAIN)),30)
        self.assertEqual(set(B.REGIMES),set(B.FUNDING))
        self.assertEqual(len(predict.settings()),8)
        self.assertEqual(len(B.CLOSED),12)
        for stage,n in zip(B.STAGES,[480,448,192]):
            q=B.jobs(stage)
            self.assertEqual(len(q),n)
            for slot in range(len(B.SEEDS)):
                self.assertEqual(sum(d[0]==slot for d in q.values()),n//8)
        for mode in B.REGIMES:
            self.assertTrue(set(B.NOMINEES)<=set(B.ARMS[mode]))
            self.assertEqual(B.BATCH%len(supply.sources(mode)),0)
        self.assertEqual(set(supply.sources("wave"))&set(supply.sources("flow")),set())

    def test_nomination(self):
        data={}
        for j,arm in enumerate(development.DEV):
            for i in range(4):
                for p in B.PLANS:
                    a=B.key("both",p,958+i,arm)
                    values={k:dict(gain=j)for k in ("oldDev","HeatingDev","oldRB","oldAcoustic")}
                    data[a]=dict(values=values,dev=1.)
        self.assertEqual(nominate.evaluate(data)["primary"],"Packet.Full")

    def test_omitted(self):
        for name in B.PLANS:
            p=reader.geometry(name)
            a=torch.randn(2,91,101,dtype=torch.double)
            maps=packet.system(a@a.transpose(1,2),p)
            v=maps["filters"].T.reshape(2,-1,75)
            R=v[:,75:150]
            m=torch.as_tensor(op.stations(p))
            # Every row of the normalized residual has zero total mass.
            self.assertLess(float(R.sum(2).abs().max()),2.e-6)
            S=m.T@m-torch.eye(75)
            self.assertLess(float((S[None]*R).abs().max()),2.e-6)
            z=torch.randn(10,75)
            for station in m:
                ix=station.bool()
                q=z.clone()
                q[:,ix]+=torch.randn_like(q[:,ix])
                def hidden(x):
                    r=R[0]
                    return x[:,ix]-(x@r.T)[:,ix]/r.diagonal()[ix]
                torch.testing.assert_close(hidden(z),hidden(q),rtol=1.e-6,atol=2.e-6)

    def test_utility_and_replay(self):
        x=torch.randn(500,75)
        y=torch.randn(500,16)
        d=dict(fit=[(x,y)])
        for name in B.PLANS:
            for arm in (*B.MAIN,"Probe"):
                m=B.network(name,arm,d)
                m.eval()
                out=m(x[:12])
                out.square().mean().backward()
                self.assertTrue(torch.isfinite(out).all())
                st=dict(weights=formal.tocpu(m.state_dict()),buffers=formal.tocpu(dict(m.named_buffers())))
                test=predict.rebuild(name,arm,st,"cpu")
                if arm=="Probe":
                    torch.testing.assert_close(test(x[:12]),out)
                    continue
                a,f,s=decision.describe(test,x[:12])
                self.assertEqual(tuple(f.shape),(12,16,26))
                cal=decision.train(a,f,y[:12]/s,231,steps=2,batch=8)
                with torch.no_grad():
                    v=predict.neural_output(test,cal,x[:12])
                    r=predict.neural_output(test,cal,x[:1])
                self.assertEqual(len(v),9)
                for t in v:
                    self.assertTrue(torch.isfinite(v[t]).all())
                    if t in ("raw","prob","adjust"):
                        torch.testing.assert_close(v[t][:1],r[t],rtol=1.e-4,atol=3.e-5)
                torch.testing.assert_close(v["raw"],modalcheck.features(m,x[:12])[0]*s,atol=1.e-5,rtol=.0001)
if __name__=="__main__":unittest.main()
