"""Synthetic unit checks for continuation, masking and the conditional bound."""
from unittest import TestCase

import torch
from . import response as r
from . import runner as rr


def sample(n=18,m=12):
    g=torch.Generator().manual_seed(87)
    x=torch.rand(n,10,8,generator=g)
    q=torch.rand(n,m,2,generator=g)
    w=torch.ones(n,m)/m
    return dict(x=x,xm=torch.ones_like(x[...,0],dtype=torch.bool),
                y=torch.randn(n,m,4,generator=g),q=q,w=w,
                sy=torch.empty(n,0,32),cm=torch.ones(n,4,dtype=torch.bool))


class ResponseTest(TestCase):
    def test_bound_sharp(self):
        p=torch.tensor([0.,.01,.1,1.,3.,300.,1e5],dtype=torch.double)
        r0=r.allowance(p,.2)
        self.assertTrue(bool((r0[1:]<r0[:-1]).all()))
        torch.testing.assert_close(r0.square()+2*p*r0,torch.full_like(p,.2))

    def test_duality(self):
        a=torch.randn(4,6,5).double()
        y=torch.randn(4,6,1).double()
        w=torch.ones(4,6).double()
        lam=.02
        _,L=r.solve(a,y,w,lam)
        q=torch.randn(3,8,5).double()
        z=torch.linalg.solve(L@L.T,q.flatten(0,1).T).T
        truth=(lam*(q*z.view_as(q)).sum(-1,keepdim=True)).sqrt()
        torch.testing.assert_close(truth,r.bound(q,L,lam).double(),rtol=1e-6,atol=1e-8)

    def test_block_isolation(self):
        train=sample()
        ref=r.Reference(train)
        f=ref.prepare(rr.visible(train))
        a=ref.blocked(train,f)
        mask=r.sectors(train['q'])==0
        altered=train['y'].clone()
        altered[mask]+=1e4
        b=ref.blocked(dict(train,y=altered),f)
        torch.testing.assert_close(a['base'][mask],b['base'][mask])
        self.assertTrue((a['base'][~mask]-b['base'][~mask]).abs().max()>1.)

    def test_prediction(self):
        train=sample()
        test=sample(6,10)
        ref=r.Reference(train)
        with self.assertRaises(ValueError):
            ref.prepare(test)
        b=rr.visible(test)
        with self.assertRaises(ValueError):
            ref.prepare(dict(b,sy=torch.zeros(6,1,32)))
        f=ref.prepare(b)
        y=r.Response()(f)
        self.assertTrue(bool(((y-f['base']).abs()<=r.allowance(f['amplification'])+1e-5).all()))
        s=ref.prepare(dict(b,q=b['q'][:,:5]))
        torch.testing.assert_close(s['base'],f['base'][:,:5],atol=1e-5,rtol=1e-5)
        torch.testing.assert_close(s['amplification'],f['amplification'][:,:5],atol=1e-5,rtol=1e-5)

    def test_matched(self):
        a,b=sample(),sample(4)
        res,m=rr.run(a,b,'HX','Response',42,120,4,matched=2,max_steps=3)
        self.assertEqual(res['steps'],3)
        self.assertGreater(res['seconds'],res['matched_seconds'])
        self.assertEqual(res['errors'],rr.score(rr.predict(m,rr.visible(b)),b))
        check,_=rr.run(a,b,'HX','Response',42,120,4,matched=2,max_steps=2)
        self.assertEqual(check['errors'],res['matched_errors'])
