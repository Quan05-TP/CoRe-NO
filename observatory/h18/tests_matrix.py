"""Independent scientific controls, model restoration, scoring inventory."""
import torch
import unittest
from . import matrix as B,nominate,predict,seal,stock,tournament,sequence,losses
from ..h15 import formal
from ..h15.source import norm


class Definition(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(75016)

    def test_match(self):
        self.assertEqual(set(stock.ALL[::2]),set(stock.sources("wave")))
        self.assertEqual(set(stock.ALL[1::2]),set(stock.sources("flow")))
        for mode,arms in B.ARMS.items():
            self.assertTrue(set(B.NOMINEES)<=set(arms))
            self.assertEqual(len(arms),len(set(arms)))
            count,pairs=B.counts(mode)
            self.assertEqual(count,len(set(stock.META)&set(stock.sources(mode)))*B.BATCH//len(stock.sources(mode)))
            self.assertIn(pairs,(60,0))
            for primary in B.NOMINEES:
                races=tournament.library(mode,primary)
                self.assertEqual(set(races["all"][1]),set(arms+B.CLOSED)-{primary})
                for a,d in races.values():
                    self.assertNotIn(a,d)
        self.assertTrue(set(B.REF)<=set(B.STRICT))
        self.assertTrue(set(B.DEV)<=set(B.MAIN))
        self.assertTrue(set(B.DEV)>=set(B.NOMINEES))
        self.assertFalse(set(v[2]for v in nominate.selection().values())&set(B.SEEDS))
        for stage in B.STAGES:
            by=B.jobs(stage)
            for seed in B.SEEDS:
                for name in B.PLANS:
                    for mode in B.stages(stage):
                        keep=[arm for i,k,q,arm,s in by.values()if k==mode and q==name and s==seed]
                        self.assertEqual(sorted(keep),sorted(B.ARMS[mode]))
        self.assertEqual(len(seal.inventory()),sum(len(B.jobs(s))for s in B.STAGES)+
                            len(B.REGIMES)*(8+2*len(B.ANALYTIC)))

    def test_reload(self):
        torch.set_num_threads(1)
        d=sequence.pair({k:torch.randn(35,20,20)for k in sequence.REQUIRED})
        for name in B.PLANS:
            x=d[name]
            data=dict(fit=[(x,d["y"])],aux={0:d["hidden"].flatten(1)})
            z,s=norm(x)
            (_,labels),=losses.dense_rows(data,1)
            for k in (*B.MAIN,"Probe","Dual.Kinetic","Dual.Transfer","Dual.Flow","Dual.Rim","Dual.Free"):
                m=B.network(name,k,data)
                if B.dense(k):
                    m.train()
                    loss=losses.learn(m,z,labels/s,len(z),len(z),B.split(k)[1])
                    loss.backward()
                    self.assertTrue(bool(torch.isfinite(loss)),k)
                    for p in m.parameters():
                        if p.grad is not None:self.assertTrue(bool(torch.isfinite(p.grad).all()),k)
                m.eval()
                with torch.no_grad():
                    p=m(z[:8])
                    self.assertTrue(bool(torch.isfinite(p).all()),k)
                    self.assertEqual(p.shape,(8,16))
                    if B.dense(k):
                        q=predict.decoded(m,z[:8],s[:8])
                        torch.testing.assert_close(q[:,m.central],p*s[:8],atol=.00006,rtol=.0005)
                    ck=dict(weights=formal.tocpu(m.state_dict()),buffers=formal.tocpu(dict(m.named_buffers())))
                    m2=predict.rebuild(name,k,ck,"cpu")
                    torch.testing.assert_close(p,m2(z[:8]))
                del m,m2,ck
