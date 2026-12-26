"""Deterministic tests independent of the held files. Run as python -m pulse38.checks."""
import torch
from relay35 import source
from . import witness,admissible,arch,cone,window,paths,protocol as A,echoes


def solve():
    # Check the deployed parity solution against a direct complex
    # two-sided ridge problem which never uses even/odd observations.
    torch.manual_seed(382821)
    r=lambda *shape:torch.randn(*shape,dtype=torch.double)
    b,n=4,13
    z=torch.arange(14,dtype=torch.double)[:,None]
    f=r(b,n)
    alpha=r(b,n).sigmoid()*.4
    a=r(b,2,2,2*n)
    h=r(b,2,2,n)
    lam=.05+r(b,1,n).square()
    u,v,_=arch.propagate(a,f,alpha,h,lam,z)
    atoms=torch.exp((1j*f-alpha)[:,:,None]*z[:,0])
    lookup=torch.stack([atoms,atoms.flip(2)],3)
    take=lookup[:,:,[0,1,13,12]]
    y=torch.complex(*a.chunk(2,3)).flatten(1,2).transpose(1,2)
    prior=torch.complex(*h.unbind(2))
    m,d=prior.unbind(1)
    addr=.5*torch.stack([m+d,m-d],2)
    weight=lam.transpose(1,2)
    g=take.mH@take+weight[...,None]*torch.eye(2,dtype=torch.cdouble)
    rhs=(take.mH@y[...,None])[...,0]+weight*addr
    x=torch.linalg.solve(g,rhs[...,None])
    dense=(lookup@x)[...,0].transpose(1,2)[:,2:12]
    torch.testing.assert_close(torch.complex(u,v),dense,rtol=1.e-10,atol=1.e-10)
    print("two-sided complex ridge verified")


def readers():
    torch.manual_seed(382923)
    bank=source.make(None,None,None,None,"cpu",True)
    x,y=torch.cat([k[:1].flatten(0,1)for k in bank]).split([75,160],1)
    for module in (arch,cone,window):
        for k in module.TYPES:
            torch.manual_seed(3812)
            opts={"size":16}if module is arch else {"rank":16}
            m=module.Reader(k,bank,width=80,**opts)
            p,q=m(x)
            obj=module.loss(p,40.*y,q,m)
            obj.backward()
            assert torch.isfinite(obj)
            assert all(t.grad is not None and torch.isfinite(t.grad).all()
                       for t in m.parameters() if t.requires_grad),k
            with torch.no_grad():
                torch.testing.assert_close(p[:2],m(x[:2])[0],atol=1.e-5,rtol=2.e-4)
                if (m.odd if module is arch else not m.native):
                    torch.testing.assert_close(p,-m(-x)[0],atol=1.e-5,rtol=4.e-4)
                if k!="PortsNative":
                    torch.testing.assert_close(p,m(x*2.5+.1)[0]/2.5,atol=8.e-5,rtol=.001)
                for action in A.FROZEN.get(k,()):
                    m.intervene=action
                    assert torch.isfinite(m(x)[0]).all()
                m.intervene=None
                torch.testing.assert_close(p,m(x)[0])
        print("gradients and symmetry",module.__name__,len(module.TYPES))
    q=window.decompose(y)
    torch.testing.assert_close(q.sum(1),y)
    torch.testing.assert_close(q.square().sum((1,2)),y.square().sum(1))


def simulations():
    for k in ("Images","Torus"):
        def draw(s):return echoes.simulate(k,s,"cpu",6,4)
        a=draw("Study")
        torch.testing.assert_close(draw("Study"),a,rtol=0.,atol=0.)
        u=torch.cat([a]+[draw(j)for j in ("Law","Tune","Verify","Check")])
        assert len(torch.unique(u.flatten(1),dim=0))==len(u)
        assert torch.isfinite(u).all()
    print("independent-role source checks")


def run():
    torch.set_num_threads(1)
    solve()
    simulations()
    readers()
    paths.check()
    witness.check()
    admissible.check()


if __name__=="__main__":run()
