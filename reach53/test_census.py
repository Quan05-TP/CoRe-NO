import unittest
import torch
import numpy as np
from . import census as c
from . import census_controls as ctrl
from .census_data import inventory,work,COUNTS,UNITS,WINDOWS,PANELS,START,SAMPLES
from .horizon_data import continuous_time
from .test_disjoint import measurements
from .frontier import objective as raw
from .aperture_source import choose,WIDTH


class CensusTests(unittest.TestCase):
    def test_grid(self):
        torch.manual_seed(95212)
        low=torch.from_numpy(np.linalg.qr(c.dct().astype(float))[0][:,1:3])
        y=c.centered(torch.randn(45,16,dtype=torch.double))
        q=c.decompose(c.centered(torch.randn_like(y)),low)
        q[:3]=0.
        q[3:6,1]=0.
        y[:2]=0.
        grid=c.query_grid().double()
        n=c.rms(q,1.e-18).squeeze(-1)
        points=c.project(y,q)
        delta,mag=c.risks(points[:,None],n,grid)
        field=torch.einsum("gd,bdk->bgk",grid,q)
        direct=c.rms(field-y[:,None],1.e-18)-c.rms(y,1.e-18)[:,None]
        torch.testing.assert_close(direct.squeeze(-1),delta[:,0],rtol=1.e-7,atol=1.e-7)
        self.assertTrue((delta.abs()<=mag.sqrt()[:,None]+1.e-7).all())
        self.assertTrue((delta[:,:,0]==0.).all())

    def test_reader(self):
        p,y=measurements()
        for name in c.ARMS:
            net=c.Census(name)
            e=c.objective(net,torch.cat((p,y),1))
            e.backward()
            self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters()),name)
            with torch.no_grad():
                a=net(p)
                w=p.clone()
                w[:,:75]*=-1.
                torch.testing.assert_close(net(w),-a,atol=1.e-6,rtol=.0001)
                w[:,:75]=1.
                self.assertTrue((net(w)==0.).all())
                u,q,unit,score,n2=net.components(p)
                self.assertTrue((score[:,0]==0.).all())
                self.assertTrue((score.abs()<1.002).all())

    def test_reference(self):
        torch.manual_seed(91709)
        x=torch.randn(24,WIDTH)
        x[:,27]=torch.arange(24)%3
        x[:,28]=1.4
        j=torch.arange(24)%6
        row=torch.cat((choose(x,j),x[:,-16:]),1)
        for k in ctrl.CANDIDATES:
            net=ctrl.build(k)
            e=ctrl.objective(net,row)
            if k in ctrl.frontier.ARMS:
                torch.testing.assert_close(e,raw(net,torch.cat((x,j[:,None].float()),1)))
            self.assertTrue(torch.isfinite(e))

    def test_clock(self):
        t=np.arange(60,dtype=float)
        self.assertEqual(continuous_time(t),24)
        t[23:25]-=2.
        self.assertEqual(continuous_time(t),25)
        with self.assertRaises(ValueError):continuous_time(-t)

    def test_members(self):
        self.assertEqual((sum(COUNTS),sum(WINDOWS)),(568,16125))
        self.assertEqual(len(SAMPLES),48)
        seen=set()
        for panel,n,m in zip(PANELS,COUNTS,UNITS):
            if panel=="Rolls":continue
            ix=[]
            units=set()
            for f in inventory():
                if f.panel!=panel:continue
                self.assertLessEqual(f.end,f.size)
                for i,j,k in work(f):
                    self.assertLess(j,f.rows)
                    self.assertNotIn((f.url,j),seen)
                    seen.add((f.url,j))
                    ix.append(i)
                    units.add(k)
            self.assertEqual(ix,list(range(n)))
            self.assertEqual(units,set(range(m)))


class PolicyTest(unittest.TestCase):
    def test_study(self):
        from . import census_study as s
        from . import census_train as t
        from .choice_fit import strata
        self.assertEqual(len(t.TRAINED),32)
        self.assertEqual(len(set(s.DESIGN.readers)),46)
        self.assertEqual(len(set(s.POLICIES)),38)
        self.assertEqual(len(strata("cpu")),t.TOTAL)
        for w in s.CONTRAST.values():
            self.assertAlmostEqual(sum(w),1.)
        for which in ("adaptive","constant","decision"):
            names,groups=s.compare(which)
            for name,entries in groups.items():
                self.assertTrue(set(entries)<=set(names[1:]),name)
                self.assertNotIn("Hindsight",entries if name!="Hindsight"else ())
            x=np.ones((6,9,len(names),2))
            tabs=list(s.hs.scores(x,which,s.compare,s.PANELS,s.FAMILIES,s.CONTRAST))
            self.assertEqual(len(tabs),12*len(names))

    def test_choice(self):
        from . import census_policy as s
        from .choice_fit import values
        torch.manual_seed(7129)
        data=torch.randn(72,WIDTH)
        data[:,27]=torch.arange(len(data))%3
        data[:,28]=.103
        z=values(data,torch.arange(len(data))%4,c.Census("Census"))
        models={k:s.build(k)for k in s.POLICY}
        for name,m in models.items():
            l=s.objective(m,z)
            self.assertTrue(torch.isfinite(l))
            l.backward()
            self.assertTrue(all(x.grad is not None and torch.isfinite(x.grad).all() for x in m.parameters()),name)
        pilot=z[:,:29].clone()
        a,r=s.decide(models,pilot,torch.arange(3))
        z[:,29:]=torch.nan
        b,t=s.decide(models,z[:,:29].contiguous(),torch.arange(3))
        self.assertEqual(a.shape,(72,23))
        self.assertEqual(t.shape,(72,16,6))
        self.assertTrue((a==b).all())
        torch.testing.assert_close(r,t)
        self.assertTrue((b[:,16:22]==torch.arange(6)).all())


class AuditTest(unittest.TestCase):
    def test_nested_signed(self):
        from . import census_audit as a
        from . import horizon_stats as hs
        from .census_study import PRNG,PANELS,UNITS
        grid=c.query_grid().double()
        p,y=measurements()
        net=c.Census("Census")
        with torch.no_grad():
            v=a.extract(net,p)
            self.assertEqual(v.shape,(36,35))
            s=a.describe(y.double(),v.double(),net(p).double(),grid)
        self.assertTrue(torch.isfinite(s).all())
        z=c.centered(y.double())
        d=a.envelope(z,-z,grid)
        self.assertTrue((d["signed"]<1.e-12).all())
        torch.testing.assert_close(d["positive"],a.norm(z))
        w=a.envelope(z,torch.zeros_like(z),grid)
        torch.testing.assert_close(w["grid"],a.norm(z))
        torch.testing.assert_close(w["signed"],a.norm(z))
        totals=a.condensed(s,np.arange(len(s))%2,2,2)
        plan=hs.design(53,PRNG,count=8,sizes=dict(zip(PANELS,UNITS)))
        q=a.summarize([totals]*8,plan,"Elastic",device="cpu")
        self.assertTrue(np.isfinite(q).all())
        self.assertEqual(len(q),62)
        self.assertTrue(len(list(a.export(q,"Elastic","time",14,"Even")))>20)


class EffectTest(unittest.TestCase):
    def test_realized_value(self):
        from . import census_effects as e
        from . import horizon_stats as hs
        rng = np.random.default_rng(4)
        b = hs.design(53, e.PRNG, count=8, sizes=dict(Elastic=2))
        raw = rng.random((8, 3, 9, 6, len(e.METHODS)))
        r = np.eye(6)[rng.integers(0, 6, raw.shape[:3])]
        x = raw[..., 0]
        z = np.zeros(x.shape[:3]+(len(e.POLICIES),))
        z[..., [e.POLICIES.index(k) for k in e.ACTIONS]] = np.concatenate(
            ((x*r).sum(3, keepdims=True), x, x.mean(3, keepdims=True),
             (x*r.mean(2, keepdims=True)).sum(3, keepdims=True), x.min(3, keepdims=True)), axis=3)
        a = e.allocations(raw, r, z)
        s = e.summarize(b, "Elastic", a, r, np.ones(9), np.arange(9)%2, device="cpu")
        lines = list(e.export("Elastic", "fixed", "all", s))
        self.assertEqual(len(lines), 9*len(e.METHODS))
        self.assertAlmostEqual(float(s[0, 0, 0]), float((x*r).sum(3).mean()))
        z[..., 0] += .003
        with self.assertRaises(AssertionError):
            e.allocations(raw, r, z)


class ZeroReference(unittest.TestCase):
    def test_mixed_roundoff_only(self):
        from . import census_effects as e
        y = np.array([.7, .1, 0., 1.e-16])
        a = np.zeros((2, 3, 4, 10, len(e.METHODS)))
        v = a[..., e.METHODS.index("Zero")]
        v[...] = y[None, None, :, None]
        v[..., 7:9] *= 1. + 2*np.finfo(float).eps
        self.assertGreater(e.check_zero(a, y), 0.)
        v[0, 0, 0, 1] += 1.e-16
        with self.assertRaises(AssertionError):
            e.check_zero(a, y)
        v[0, 0, 0, 1] = .7
        v[0, 0, 2, 7] += 1.e-23
        with self.assertRaises(AssertionError):
            e.check_zero(a, y)
