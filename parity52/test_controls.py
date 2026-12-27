"""End-to-end synthetic inventory, group, and report check. No target files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from . import statistics as Z,forward as F,analysis as A
from . import controls as K,layer as L,paired as P
import torch


class TestReport(unittest.TestCase):
    def test_field_report(self):
        rng=np.random.default_rng(3829)
        key="LayerDNS"
        m=np.array([[0,a,s,t] for a in range(12)for t in (1,5,20)
                    for s in (1,2)for _ in range(48)],dtype="i")
        y=rng.normal(size=(len(m),16))
        tab=Z.Tabulate(key,m,y)
        a=rng.normal(size=(len(y),3,16)).astype("f")
        b=np.zeros_like(a)
        for k in F.ALL:
            if k==F.PROPOSAL:continue
            tab.add("Cross",None,(k,),dict(pred=(b if k=="Hold"else a)[None]))
        conf=rng.normal(size=(len(y),3,4))

        for clock in A.G.CLOCKS:
            for slot in range(8):
                tab.add("Cross",(clock,slot),(F.PROPOSAL,),dict(pred=a[None],confidence=conf))
        scores=tab.finish()
        study=A.Study(key,tab.index,scores)
        with TemporaryDirectory()as d:
            folders=Path(d)
            rows=study.report(folders)
            for k in ("decision","strata","selective"):
                self.assertTrue(rows[k])
                self.assertTrue((folders/(k+".csv")).is_file())
            self.assertTrue(all("noStencil"in r for r in rows["strata"]))
            self.assertTrue(all(r["replicated"] for r in rows["decision"]))

    def test_mechanisms(self):
        torch.set_num_threads(1)
        torch.manual_seed(725)
        v=F.U.S.source("Cross","cpu",1,4)
        for k in K.ALL:
            n=K.build("Cross",k)
            self.assertLess(abs(sum(q.numel()for q in n.parameters())/712156.-1.),.03)
            loss=n.loss(v,None)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()for p in n.parameters()))
            with torch.no_grad():
                a=v[:31,:75]
                y=n(a)
                torch.testing.assert_close(y,n(a.flip(0)).flip(0),atol=.0001,rtol=.0001)
                if k not in ("WideFree","TrunkFree","WideGate"):
                    torch.testing.assert_close(n(-a),-y,atol=.0001,rtol=.0001)

    def test_layer(self):
        solver=L.Solver(96,50000,1.)
        a=solver.initial(175)
        np.testing.assert_allclose(solver.project(a),a,atol=1.e-13)
        for _ in range(12):a=solver.step(a,.005)
        y=L.irfft2(a)
        np.testing.assert_allclose(y,-y[:,:,(-np.arange(96))%96],atol=1.e-12)
        # Exact stationary conduction and a horizontally uniform decay mode.
        self.assertFalse(solver.rhs(a*0.).any())
        z=np.sin(2.*np.pi*np.arange(96)/96.)
        c=np.zeros_like(y)
        c[1]=z[None]
        expected=np.zeros_like(c)
        expected[1]=-np.pi**2/np.sqrt(50000.)*c[1]
        np.testing.assert_allclose(L.irfft2(solver.rhs(L.rfft2(c))),expected,atol=1.e-12)
        x,m=L.windows(np.zeros((len(L.TICKS),96,49)),6)
        self.assertEqual(x.shape,(144,5,63))
        self.assertEqual(m.shape,(144,4))
        self.assertEqual(set(m[:,1]),{3})

    def test_confirmation_average(self):
        data={}
        for key in F.HELD:
            n=Z.MULT[key][0]
            x=np.ones((2,8,3,len(F.ALL),n),dtype=float)
            x[:,:,:,A.I,:]=.75
            if key=="Interface":x[:,:,:,A.I,-1]=1.75
            data[key]=x
        for row in P.compare(data):
            if row["pool"]!="same" or row["rule"]!="panel":continue
            expected=.75 if row["paired99"] else .75+.01/(2 if row["panel"]=="Waves" else 6)
            self.assertAlmostEqual(row["risk"],expected)
            self.assertEqual(row["wins"],8)


if __name__=="__main__":unittest.main()
