"""Secondary risks use one sealed forecast and fixed public units."""
from unittest import TestCase,main
import numpy as np
from . import analysis_mechanism as M
from . import analysis_risk as T
from . import recipe as R
from .recipe import B


class Checks(TestCase):
    def test_profile(self):
        y=np.random.default_rng(7137).normal(size=(81,500))
        p,s=M.profile(y,y)
        self.assertEqual(len(p),30)
        self.assertEqual(len(s),34)
        for value in p:
            self.assertAlmostEqual(value["skill"],100.)
            self.assertAlmostEqual(value["coherence"],1.)
        for value in s:self.assertAlmostEqual(value["gain"],100.)
        p,s=M.profile(-y,y)
        for v in p:
            self.assertAlmostEqual(v["skill"],100. if v["near"]!=v["far"]else -300.)

    def test_brier(self):
        a=np.ones((25,16))
        y=a.copy()
        y[::2]*=-1.
        p=(y[:,0]>0.).astype(float)
        stat,bins,rules=M.classify(y,a,p,2.*p-1.,a*0.,np.ones(len(y)))
        self.assertEqual(stat["auc"],1.)
        self.assertEqual(stat["brier"],0.)
        self.assertEqual(len(bins),2)
        for r in rules:
            self.assertAlmostEqual(r["risk"],13./25)
            self.assertEqual(r["accepted_gain"],100.)

    def test_contacts(self):
        y=np.full((5,16),.75)
        field=np.ones((5,500))
        step=np.full((5,4),.25)
        step[:,1]=1.
        v=dict(timed=y.copy(),fields=field*.75,decision=step,local=field*0.,
               full=field.copy(),weights=np.ones((5,11))/11.)
        v["decision"][:,0]=.75
        v["decision"][:,2]=.75
        q,rows=M.contacts(y,v,np.ones(len(y)))
        self.assertEqual(q["chosen"],0.)
        self.assertEqual(q["action_mae"],0.)
        self.assertEqual(q["reduction_left"],100.)
        self.assertEqual(q["headroom_pts"],0.)
        self.assertAlmostEqual(q["error"],0.,places=5)
        self.assertEqual(sum(t["n"]for t in rows),10)

    def test_rows(self):
        rng=np.random.default_rng(68693)
        n=32
        y=rng.normal(size=(n,500))
        f=rng.normal(size=y.shape)
        g=rng.normal(size=y.shape)
        a=rng.uniform(size=(n,1))
        full=f+a*(g-f)
        d=np.column_stack((a,rng.uniform(size=(n,3))))
        v=dict(fields=full,timed=full[:,B.CENTER],decision=d,
               local=f,full=g,valid=rng.uniform(size=(n,2)),
               weights=rng.uniform(size=(n,11)),judgement=rng.uniform(size=(n,12)))
        items=list(M.rows({},y,v,np.ones(n),np.ones(n)))
        self.assertEqual(sum(k=="event"for k,_ in items),7)
        self.assertEqual(sum(k=="action"for k,_ in items),1)
        self.assertEqual(sum(k=="release"for k,_ in items),21)
        v["judgement"]=v["judgement"][:,:8]
        self.assertEqual(len(list(M.events(y[:,B.CENTER],v,np.ones(n),np.ones(n)))),5)


if __name__=="__main__":main()
