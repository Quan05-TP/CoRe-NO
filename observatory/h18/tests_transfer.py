"""Temporal transport, pair validation and nonlinear phase rules."""
import unittest
import numpy as np
import torch
from . import advance as A,scattering as S,chambers,slices,sequence,losses,optim
from ..h17 import dense,propagation
from ..h15 import reader

class Check(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(2945)
        a=sequence.pair({k:torch.randn(11,20,20)*.02+torch.randn(11,1,1)for k in sequence.REQUIRED})
        self.raw=a
        self.data={"fit":[(a["FourHybrid"],a["y"])],"aux":{0:a["hidden"].flatten(1)}}

    def test_sampling(self):
        g=torch.Generator(device="cpu").manual_seed(195)
        ids=optim.sample([120,42,120,92],16*32,g,2).view(4,16,-1).transpose(0,1)
        self.assertTrue(torch.equal(ids[:,2:,::2]+1,ids[:,2:,1::2]))
        self.assertTrue((ids[:,2:,::2]%2==0).all())
        self.assertTrue((ids[:,3]>=282).all())
        with self.assertRaises(ValueError):optim.sample([2,7],16,g,1)

    def test_pairs(self):
        (x,y),=losses.dense_rows(self.data,1)
        v=y/A.ascent.norm(x)[1]
        f=v[:,16:516].view(-1,5,100)
        p=losses.physical_pair(v[:,-1],f)
        torch.testing.assert_close(p[::2,2:],p[1::2,1:4],atol=3.e-6,rtol=3.e-6)
        self.assertLess(max(map(float,losses.paired(f,f,v[:,-1]))),1.e-6)
        self.assertGreater(float(losses.paired(f*0,f,v[:,-1])[0]),.1)
        self.assertLess(float(losses.paired(f.roll(2,0),f,v[:,-1])[1]),
                         float(losses.paired(f.roll(2,0),f,v[:,-1],"Shuffled")[1]))


    def test_group(self):
        x=torch.randn(12,3,2,2,dtype=torch.double)
        angle=torch.randn(12,3,dtype=x.dtype)
        a,b=torch.randn(2,12,3,2,dtype=x.dtype)
        u=A.shift(A.shift(x,angle,a),angle,b)
        torch.testing.assert_close(u,A.shift(x,angle,a+b))
        torch.testing.assert_close(u.square().sum((-2,-1)),x.square().sum((-2,-1)))
        torch.testing.assert_close(x,A.shift(A.shift(x,angle,a),angle,-a))

    def test_carrier(self):
        t=torch.randn(7,31,4,dtype=torch.double)
        a=torch.randn(7,31,1,dtype=torch.double)
        q=A.unit(t)
        s=A.unit(a+t)
        torch.testing.assert_close(S.phase(s),S.phase(q))
        u,v,m=torch.randn(3,7,31,dtype=torch.double)
        torch.testing.assert_close(A.multiply(A.unit(u*m),A.unit(v*m)),A.unit((u+v)*m))

    def test_geometry(self):
        a=chambers.masks(11,180,7211)
        self.assertTrue((a.mean((1,2))<.6).all())
        rng=np.random.default_rng(2158)
        for m in range(3,10):
            self.assertEqual(len(chambers.tree(m,rng,0)),(m-1)**2)
        for plan in ("FourHybrid","Thermal1Now"):
            p=reader.geometry(plan)
            g=reader.group(plan)
            mat,_,_=A.coherence.legs(p,g)
            self.assertEqual(len(S.points(p,g)),mat.shape[1])
            torch.testing.assert_close(S.points(p,g)[mat[0].abs().argmax(0),:2],
                                       torch.tensor(p[:,:2]*2-19).float())


    def test_dense(self):
        for name in ("FourHybrid","Thermal1Now"):
            x=self.raw[name]
            z,s=A.ascent.norm(x)
            self.data["fit"]=[(x,self.raw["y"])]
            (x,y),=losses.dense_rows(self.data,1)
            for family,kind in [(A,"Kinetic"),(A,"Implicit"),(A,"Direct"),
                                (S,"Lock"),(S,"Independent"),(None,"MLP")]:
                m=family.build(name,kind,self.data)if family else dense.Comparator(kind,reader.geometry(name))
                p,f=losses.fields(m,z,6)
                torch.testing.assert_close(p[-6:],f[:,m.central])
                torch.testing.assert_close(m(z[:2]),p[:2],rtol=.001,atol=.00001)
                loss=losses.learn(m,z,y/s,len(y),len(y))
                loss.backward()
                self.assertTrue(np.isfinite(float(loss.detach())))
                for param in m.parameters():
                    if param.grad is not None:self.assertTrue(torch.isfinite(param.grad).all())
                # The time origin can only influence the estimate through
                # the measured trace. It is not a scalar input.
                q=z.clone()
                q[1::2]+=17.
                torch.testing.assert_close(m(q)[::2],p[::2])

    def test_simulation(self):
        p,rho,k=chambers.geometry(60,18,24570,"cpu")
        self.assertTrue(p.std()>.01 and rho.min()>=np.exp(-1)-1.e-6)
        b=slices.rolls.PlateBox(4,48,2456,"cpu",dt=.02)
        for half in (0,1):
            def evolve():b.state.copy_(b.step(b.state))
            d=slices.episode(evolve,slices.origin(b,8831,half,"cpu"),42,1)
            self.assertLess(b.wall_error(),.0002)
            self.assertEqual(d["y"].shape,(8,16))
            self.assertTrue(d["y"].std()>0.)
