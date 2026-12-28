import unittest
from .span import *
from .budget import configure


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        configure()
        torch.manual_seed(159)
        self.layout=LAYOUTS[-1]
        self.obs=torch.randn(23,7,25)
        self.clock=torch.arange(7,dtype=torch.float32).expand(23,7)
        self.y=torch.randn(23,16)
        self.pool=dataset(self.obs,self.clock,self.layout,self.y)

    def test_information(self):
        x=self.pool
        order=torch.arange(len(x))%5
        packet=reveal(x,order)
        for i in range(len(x)):
            torch.testing.assert_close(packet[i,:25],self.obs[i,4-order[i]])
            self.assertEqual(float(packet[i,-1]),2.+int(order[i]))
        z=self.obs.clone()
        z[:,:5]*=-3.
        alternate=dataset(z,self.clock,self.layout,-self.y)
        self.assertTrue(torch.equal(x[:,:57],alternate[:,:57]))
        for i in range(len(x)):
            z[i,4-order[i]]=self.obs[i,4-order[i]]
        new=dataset(z,self.clock,self.layout,-self.y)
        torch.testing.assert_close(packet,reveal(new,order),atol=0.,rtol=0.)
        clock=torch.arange(7,dtype=torch.float32).square().expand(23,7)
        q=dataset(self.obs,clock,self.layout,self.y)
        torch.testing.assert_close(reveal(q,order)[:,77],(36.-(4.-order)**2)/11.)

    def test_readers(self):
        batch=read_train(self.pool,194)
        for variant in READERS:
            m=Readout(variant)
            self.assertTrue(torch.isfinite(read_loss(m,batch,.8)))
            p=batch[:,:78]
            x=p.clone()
            x[:,:75]*=-1.
            torch.testing.assert_close(m(p),-m(x),atol=2.e-6,rtol=1.e-5)
            if variant=="Recent":
                q=p.clone()
                q[:,77]+=2.
                q[:,:25]+=100.
                torch.testing.assert_close(m(q),m(p),atol=0.,rtol=0.)
        value,losses=payoff(m,self.pool)
        for v in SELECTORS:
            z=Selector(v)
            self.assertTrue(torch.isfinite(value_loss(z,value,.8)))
            with self.assertRaises(AssertionError):z(self.pool)
        self.assertEqual(losses.shape,(len(self.pool),5))

    def test_reward(self):
        # Alternative 1 wins more often but gives higher expected cost.
        a=torch.tensor([[1.,0.],[1.,0.],[0.,4.]])
        self.assertEqual(a.argmin(-1).bincount().argmax(),1)
        self.assertEqual(a.mean(0).argmin(),0)
        b=(a.mean(1,True)-a)/a.mean(1,True)
        self.assertEqual(b.mean(0).argmax(),1)
        c=(a.mean(1,True)-a)/4.
        self.assertEqual(c.mean(0).argmax(),0)
