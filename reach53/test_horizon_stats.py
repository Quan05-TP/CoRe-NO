import unittest
import numpy as np
from .horizon_stats import design,summary,comparison,scores,risk,group,collapse,POLICIES


class TestReweight(unittest.TestCase):
    def test_value(self):
        rng=np.random.default_rng(106595)
        n=12
        ids=np.repeat(np.arange(3),[2,4,6])
        h=rng.uniform(.1,1.1,(8,3,n,6,1,2))
        f=np.eye(6)[rng.integers(6,size=(8,3,n))]
        a=rng.uniform(.1,1.1,(8,3,n,len(POLICIES),2))
        k=POLICIES.index("Matched")
        a[:,:,:,k]=(h[...,0,:]*f.mean(2,keepdims=True)[...,None]).sum(3)
        y=rng.uniform(.3,1.,(n,2))
        d=dict(policy=a,freq=f,full=h,target=y)
        plan=design(19,33101,count=8,sizes=dict(p=3))
        for gaps in ([1],[0,1,2]):
            z=risk(plan,"p",collapse(d,ids,"decision"),gaps,"cpu",block=5)
            for i in range(len(z)):
                take=np.repeat(np.arange(n),plan.panels["p"][i].astype(int)[ids])
                g=h[:,gaps][:,:,take,:,:, :]
                w=f[:,gaps][:,:,take].mean(2)
                e=(g[:,:,:,:,0]*w[:,:,None,:,None]).sum((2,3)).mean(1)
                np.testing.assert_allclose(z[i,k],(plan.seeds[i]@e)/8./y[take].sum(0))

    def test_boot(self):
        for which in ("decision","adaptive","constant"):
            names,g=comparison(which)
            fake=np.ones((5,20,len(names),2))
            fake[:,:,0]=.9
            if which=="decision":fake[:,:,-1]=.2
            v=list(summary(fake,which))
            line=next(a for a in v if a["reference"]=="Envelope"and a["panel"]=="Macro")
            assert line["passed"]and abs(line["gain_pc"]-10.)<1.e-6
            assert len(list(scores(fake,which)))==10*len(names)
