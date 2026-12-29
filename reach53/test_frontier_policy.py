import unittest
import torch
from .frontier_policy import (OFFSET,LENGTH,L,BASE,COUNT,SLOTS,N,PAIRS,trial,objective,
                             build,incidence,strata,POLICY,ORDERS,decide)
from .frontier import Ray
from .frontier_data import inventory,work
from .aperture_source import WIDTH


class Exchange(unittest.TestCase):
    def test_graph(self):
        a,m=incidence("Exchange")
        self.assertEqual(m.sum(),15)
        y=torch.randn(21,N)
        arc=-y@a.T
        torch.testing.assert_close(arc@a/N,y.mean(1,True)-y)
        torch.testing.assert_close(-arc[:,:N-1],y[:,:1]-y[:,1:])
        self.assertEqual(len(PAIRS),15)

    def test_inputs(self):
        files=list(inventory())
        self.assertEqual(len(files),23)
        self.assertEqual(sum(len(list(work(f)))for f in files),460)
        self.assertTrue(all(j>=24 for f in files[3:]for i,j,k in work(f)))
        u=strata(BASE+COUNT*SLOTS,"cpu")
        self.assertEqual(sum(u[:12].tolist()),6)
        self.assertEqual(int(u[BASE:].sum()),SLOTS*COUNT*3//4)

    def test_equivariance(self):
        torch.manual_seed(331995)
        bank=torch.randn(64,WIDTH)
        bank[:,27]=torch.arange(64)%3
        bank[:,28]=.1
        p=bank[:,:LENGTH]
        z=torch.cat([p,bank.new_zeros(64,1),trial(bank,Ray("Resolvent"))],1)
        self.assertEqual(z.shape[1],OFFSET+L+N)
        models={}
        for name in POLICY:
            a=build(name)
            v=objective(a,z)
            self.assertTrue(torch.isfinite(v))
            v.backward()
            self.assertTrue(all(w.grad is not None and torch.isfinite(w.grad).all()for w in a.parameters()))
            models[name]=a
        p2=p.clone()
        p2[:,:27]=-p2[:,:27]
        prior=torch.tensor([0,3,4])
        u,v=decide(models,p,prior)
        self.assertEqual(u.shape,(64,len(ORDERS)))
        self.assertEqual(v.shape,(64,len(POLICY),N))
        torch.testing.assert_close((u,v),decide(models,p2,prior))
