"""Checks of the scalar optimum, the loss labels and the actual estimator."""
import unittest
import torch
from . import response as R,signals as S,forward as P,analysis as A


class Response(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(49137)

    def test_saturation_and_plateau(self):
        x=torch.tensor(R.KNOTS,dtype=torch.float64)
        z=torch.stack([x-2.5,x+1.,x-.61,(x-.75).clamp_max(0.),x*0.,x-2.,x-.25])
        expect=x.new_tensor([2.,0.,.61,.75,0.,2.,.25])
        torch.testing.assert_close(R.solution(z,x),expect)

    def test_directional_derivative(self):
        u=torch.randn(128,16,dtype=torch.float64)
        y=torch.randn_like(u)
        u[0]=0.
        y[1]=0.
        def norm(x):return (x.square().mean(-1)+1.e-5).sqrt()
        t=torch.tensor(R.KNOTS,dtype=u.dtype).repeat(len(u),1).requires_grad_()
        delta=t[:,:,None]*u[:,None]-y[:,None]
        grad,=torch.autograd.grad(norm(delta).sum(),t)
        q=(delta*u[:,None]).mean(-1)/(norm(delta)*norm(u)[:,None])
        torch.testing.assert_close(q*norm(u)[:,None],grad)
        self.assertTrue((torch.diff(q,dim=1)>=-1.e-10).all()and(q.abs()<=1.).all())

    def test_architecture(self):
        v=S.source("Cross","cpu",1,4)[:64]
        x=v[:,:75]
        for k in R.NAMES:
            net=R.factory("Cross",k)
            loss=net.loss(v,None)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(t.grad is not None and torch.isfinite(t.grad).all()for t in net.parameters()))
            with torch.no_grad():
                y,s,base,q,_,_,_,g,_=net.dispatch(x)
                self.assertTrue(((g>=0.)&(g<=2.)).all())
                self.assertTrue((torch.diff(q,dim=-1)>=-1.e-6).all())
                torch.testing.assert_close(y*s,-net(-x),rtol=2.e-4,atol=1.e-5)
                torch.testing.assert_close(net(x*4.),y*s*4.,rtol=2.e-4,atol=1.e-5)
                self.assertTrue(torch.isfinite(net(torch.zeros_like(x))).all())
                if k=="NoCurve":torch.testing.assert_close(y,base)
                if k=="NoBank":
                    net.mode="NoLearned"
                    torch.testing.assert_close(net(x),torch.zeros_like(base))

    def test_dimensions(self):
        self.assertEqual((len(P.LEARNED),len(P.PLAIN),len(P.ALL)),(21,27,40))
        self.assertEqual(set(P.ALL)-set(P.RIVALS),{P.PROPOSAL})
        self.assertNotIn(A.I,A.POOLS["same"])
        self.assertEqual(len(list(A.A.inventory(A.Path("."),"Stages"))),341)
        with torch.no_grad():
            x=S.source("Cross","cpu",1,4)[:5,:75]
            for k in P.LEARNED:
                out=P.learned(P.factory("Cross",k).eval(),[x]*3)
                P.check(k,out,len(x))


if __name__=="__main__":unittest.main()
