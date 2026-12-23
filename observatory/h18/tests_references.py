"""Control models and observable strain."""
import unittest
import torch
from . import aperture,sequence,losses,references
from ..h15.source import norm

class Check(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(80520)
        torch.set_num_threads(1)
        self.frames=sequence.pair({k:torch.randn(10,20,20)for k in sequence.REQUIRED})

    def test_arrival(self):
        x=self.frames["FourHybrid"]
        torch.testing.assert_close(aperture.probe(norm(x)[0]),
                                   aperture.probe(norm(1.+4.*x)[0]),atol=5.e-5,rtol=.001)
        c=aperture.probe(norm(torch.ones_like(x))[0])
        self.assertTrue(c.isfinite().all())
        for k in ("Thermal1Now","FourHybrid"):
            plan=aperture.reader.geometry(k)
            D=aperture.geometry(plan)
            self.assertEqual(D.shape,(5,75,75))
            self.assertLess(D.sum(-1).abs().max().item(),1.e-6)
            t=torch.tensor(plan[:,2]).float()
            torch.testing.assert_close((D[1]@t)[D[1].abs().sum(-1)>0],
                                  torch.ones_like((D[1]@t)[D[1].abs().sum(-1)>0]))
            torch.testing.assert_close(D[2:4]@t,torch.zeros(2,75))

    def test_dense_controls(self):
        for name in ("FourHybrid","Thermal1Now"):
            a=self.frames
            data=dict(fit=[(a[name],a["y"])],aux={0:a["hidden"].flatten(1)})
            (x,y),=losses.dense_rows(data,1)
            z,s=norm(x)
            for kind in ("Recurrent","Voronoi","Grounded","Kinetic","Free","Implicit","Pencil"):
                if kind in ("Recurrent","Voronoi","Grounded"):
                    r=references.build(name,kind)
                else:
                    r=aperture.build(name,kind,data)
                r.train()
                score=losses.learn(r,z,y/s,len(x),len(x),"Consistency")
                score.backward()
                self.assertTrue(torch.isfinite(score))
                self.assertTrue(all(torch.isfinite(p.grad).all()for p in r.parameters()if p.grad is not None))
                r.eval()
                out=r(z)
                f,h=losses.fields(r,z,len(z))
                torch.testing.assert_close(out,f)
                torch.testing.assert_close(out,h[:,r.central],rtol=.0003,atol=.00001)
                torch.testing.assert_close(out[:1],r(z[:1]),rtol=.0003,atol=.00001)
                if kind=="Grounded":
                    with torch.no_grad():
                        for p in r.teacher.parameters():p.add_(1.)
                    torch.testing.assert_close(out,r(z))
                    synced=list(r.encoder.parameters())[0]
                    step=list(r.teacher.parameters())[0]
                    before=step.detach().clone()
                    r.update_teacher()
                    torch.testing.assert_close(step,before*.992+synced*.008)
                    self.assertTrue(all(t.grad is None for t in r.teacher.parameters()))
