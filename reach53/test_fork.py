import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from .source import INDEX
from .fork_plan import LAYOUTS,PRIMARY,purchase,encode_common,options,SITES,ORDERS
from .fork import Clock,soft,prepare,loss,margin,LEARNED,orders
from .fork_fit import section
from .fork_blind import decide
from .span import dataset
from .cut_plan import packet
from .fork_score import (shuffled,mode_cost,analysis,assess,UNITS,PANELS,TICKS,
                         METHODS,MID,PAST,COUNTS,combine,measure)
from .inference import design


class Fork(unittest.TestCase):
    def test_packet(self):
        rng=np.random.default_rng(52771)
        x=rng.normal(size=(21,5,len(SITES))).astype("f")
        t=rng.uniform(.5,1.5,size=(21,5)).cumsum(1)
        for j,l in enumerate(LAYOUTS):
            a=encode_common(x[:,[2,4]],t,j)
            b=options(x[:,[3,0]],j)
            for m in range(2):
                q=packet(x,t,"clean","Wave",2*j+m)[0]
                z=purchase(torch.tensor(a),torch.tensor(b[:,m]),torch.full((len(x),),m))
                np.testing.assert_array_equal(z.numpy(),q)
                partial=x.copy()
                partial[:,[0,1,3]]=np.nan
                # Unpurchased queries cannot affect the 50-value context.
                np.testing.assert_array_equal(encode_common(partial[:,[2,4]],t,j),a)

    def test_training_order(self):
        n=7
        x=torch.randn(n,7,25)
        y=torch.randn(n,16)
        t=torch.arange(7).float().expand(n,7)
        for j,l in enumerate(LAYOUTS):
            z=section(dataset(x,t,l,y),j)
            torch.testing.assert_close(z[:,:50],x[:,[4,6]].flatten(1))
            torch.testing.assert_close(z[:,68:118],x[:,[5,2]].flatten(1))
            torch.testing.assert_close(z[:,-16:],y)
            for v in range(2):
                p=purchase(z[:,:68],z[:,68+v*25:93+v*25],torch.full((n,),v))
                ix=[4,5,6]if v==0 else [2,4,6]
                torch.testing.assert_close(p[:,:75],x[:,ix].flatten(1))
                self.assertTrue((p[:,75]==INDEX[PRIMARY[2*j+v],0]).all())

    def test_gradient(self):
        torch.manual_seed(305)
        x=torch.randn(12,68)
        x[:,50]=INDEX[LAYOUTS[0],0]
        x[:,51:59]=1.
        x[:,60:]=1.
        y,a,b=(torch.randn(len(x),16)for _ in range(3))
        b[0]=a[0]
        bank=prepare(x,y,a,b)
        self.assertEqual(float(bank[0,71]),.5)
        nets={k:Clock(k)for k in LEARNED}
        for k,m in nets.items():
            z=loss(m,bank,.36)
            z.backward()
            self.assertTrue(torch.isfinite(z))
            self.assertTrue(all(torch.isfinite(q.grad).all()for q in m.parameters()if q.grad is not None))
            q=x.clone()
            q[:,:50]*=-2
            q[:,:50]+=3.
            torch.testing.assert_close(m(x),m(q),atol=2.e-5,rtol=1.e-4)
        d=torch.zeros(6,dtype=torch.long)
        z=orders(nets,x,d)
        self.assertEqual(z.shape,(12,len(ORDERS)))

    def test_weight(self):
        torch.manual_seed(3)
        a,b,m=margin(*(torch.randn(113,16,dtype=torch.float64)for _ in range(3)))
        p=soft(a,b,m)
        torch.testing.assert_close((2*p-1)*m,a-b)
        self.assertAlmostEqual(float((p*m).sum()/m.sum()),.5+float((a-b).mean()/m.mean())*.5)

    def test_loss(self):
        rng=np.random.default_rng(117)
        pred=rng.normal(size=(6,48,2,16))
        y=rng.normal(size=(48,16))
        choice=rng.integers(2,size=(6,48,len(ORDERS)))
        choice[:,:,MID]=0
        choice[:,:,PAST]=1
        z=mode_cost(y,pred,choice)
        m=measure(y,pred,np.zeros((6,48,2)))
        np.testing.assert_allclose(z[:,:,MID,0]-z[:,:,PAST,0],m[:,:,3])
        np.testing.assert_allclose(np.where(choice[:,:,0],z[:,:,PAST,0],z[:,:,MID,0]),z[:,:,0,0])
        out=combine(z,np.arange(48)%7,7)
        np.testing.assert_allclose(out.sum(0),z.sum(1))

    def test_shuffle(self):
        a=np.random.default_rng(125).uniform(.1,2.,(8,3,2,len(METHODS),2))
        a[:,:,:,-1]=a[0,:,:,-1]
        n=np.array([2,3,1])
        c=np.ones((8,3,2))
        plan=design(11,seed=453,sizes={"A":3})
        z=shuffled(plan,"A",a,c,n)
        for k,(s,w)in enumerate(zip(plan.seeds,plan.panels["A"])):
            v=(w[None,:,None]*c).sum(1)/(w@n)
            x=a[:,:,:,MID]+v[:,None,:,None]*(a[:,:,:,PAST]-a[:,:,:,MID])
            u=(s[:,None,None,None]*w[None,:,None,None]*x).sum((0,1,2))/8
            b=(w[:,None,None]*a[0,:,:,-1]).sum((0,1))
            np.testing.assert_allclose(z[k],u/b)


if __name__=="__main__":unittest.main()
