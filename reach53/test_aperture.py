import unittest
import numpy as np
from .aperture import (contract,design,catalog,N,NAMES,COMMON,PRICE,GAPS,
                        available,start,finish,make_packet)
from .rim_plan import rings
from .aperture_linear import law,decide,objective,posterior,stats


class TestPlan(unittest.TestCase):
    def test_scope(self):
        k=contract()
        a=catalog()
        np.testing.assert_array_equal(k["union"][k["index"]],k["layout"])
        for g in GAPS:
            s=design(g)
            assert s.shape==(N,75,3)
            common=set(map(tuple,s[0,:27]))
            assert len(common)==27
            for i,row in enumerate(s):
                assert len(set(map(tuple,row)))==75
                assert set(map(tuple,row[:27]))==common
                assert min(np.max(abs(row[:,:2]+.5),axis=1))>=g+1.5
                assert max(row[:,2])==0 and min(row[:,2])>=-4
                if i<2:assert set(map(tuple,row[:,:2]))==set(rings(g)[i+2])
                for h in range(8):
                    code=GAPS.index(g)*N+i
                    order=a["order"][code,h]
                    np.testing.assert_array_equal(np.sort(order),np.arange(75))
                    fixed=a["meta"][code,0]
                    rotated=a["meta"][code,h]
                    np.testing.assert_array_equal(fixed[27:],rotated[27:])

    def test_private(self):
        rng=np.random.default_rng(433)
        X=rng.normal(size=(N,5,225))
        obs=available(X)
        for i,g in enumerate(GAPS):
            act=np.arange(N)
            paid=contract()["index"][i]
            pilot=start(obs,g)
            pred=finish(obs,g,act,pilot)
            changed=np.full_like(obs,np.nan)
            np.put_along_axis(changed,paid,pred,axis=1)
            np.testing.assert_array_equal(finish(changed,g,act,pilot),pred)
            np.testing.assert_array_equal(start(changed,g),pilot)
            pp=make_packet(pred,act,g,np.ones(N))
            assert pp.shape==(N,77)
            with self.assertRaises(ValueError):finish(obs,g,act+1,pilot)
            with self.assertRaises(ValueError):finish(obs,g,act,pilot+1.)

    def test_post(self):
        rng=np.random.default_rng(13411)
        obs=rng.normal(size=(23,COMMON))
        d=design(14)
        p=law(d[0,:COMMON])
        rules=list(map(law,d))
        a=decide(obs,p,rules)
        b=decide(23.-7.*obs,p,rules)
        assert len(a)==len(b)==12
        for k in a:np.testing.assert_array_equal(a[k],b[k])
        for r in rules:assert np.all(objective(r[-2])<=objective(p[-2])+1.e-9)
        with self.assertRaises(AssertionError):posterior(np.ones((12,75)),p)

    def test_frequencies(self):
        from .metrics import loss
        rng=np.random.default_rng(894)
        y=rng.normal(size=(7,16))
        x=rng.normal(size=(7,N,16))
        z=np.arange(7)%N
        r=stats(y,x,z)
        v=np.mean([stats(y,x,np.roll(z,i))["spatial"] for i in range(7)])
        assert abs(v-r["permuted"])<1.e-12
        assert abs(sum(r[n]for n in NAMES)-1)<1.e-12
        assert np.isclose(stats(y,y[:,None]+0*x,z)["spatial"],0.)


class TestApertureReader(unittest.TestCase):
    def test_timing(self):
        from .aperture_reader import precompute
        z=precompute()
        for j,op in enumerate(z["directions"]):
            p=z["meta"][j]*np.array([16.,16.,4.])
            for h in range(8):
                x,y,t=p[h].T
                # Some BLAS implementations fuse multiply-add for the two
                # nonzero coefficients at thirds. Bound cancellation in fp64.
                tol=128*np.finfo(float).eps*max(1.,np.abs(p[h]).max())
                np.testing.assert_allclose(t@op[:,150:225],1.,atol=tol,rtol=0.)
                for w in (x,y):
                    np.testing.assert_allclose(w@op[:,150:225],0.,atol=tol,rtol=0.)
                    np.testing.assert_allclose((w*t)@op[:,225:],w@op[:,:150],atol=tol,rtol=0.)
                np.testing.assert_allclose(t@op[:,:150],0.,atol=tol,rtol=0.)
                r=(x@op[:,:150])**2+(y@op[:,:150])**2
                ok=np.ones(75)
                ok[[8,17,26]]=0
                np.testing.assert_allclose(r,np.tile(ok,2))

    def test_no_unpaid(self):
        import torch
        from .aperture_source import generate,choose
        from .aperture_reader import ARMS,Chord,objective
        data=generate(0,0,1,n=3,repeats=4,device="cpu")
        choice=torch.arange(len(data))%6
        x=choose(data,choice)
        bad=data.clone()
        exposed=bad[:,29:-16].reshape(len(bad),N,PRICE)
        mask=torch.arange(N)[None]!=choice[:,None]
        exposed[mask]=float("nan")
        bad[:,-16:]=float('nan')
        torch.testing.assert_close(x,choose(bad,choice))
        for name in ARMS:
            r=Chord(name)
            a=x.clone()
            a[:,:75]=-x[:,:75]
            torch.testing.assert_close(-r(x),r(a))
            v=objective(r,torch.cat((data,choice.float()[:,None]),1))
            assert torch.isfinite(v)
            v.backward()
            assert all(z.grad is not None and torch.isfinite(z.grad).all()for z in r.parameters())
