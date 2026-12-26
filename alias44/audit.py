"""Tests with no access to the reserved cohorts."""
import math
import torch
from design43 import audit_paths,screen
from . import roots as S


def polar(a):return torch.cat([a.cos(),a.sin()],-1)


def phase():
    rng=torch.Generator().manual_seed(41443)
    x=2.*math.pi*torch.rand(19,40,dtype=torch.float64,generator=rng)-math.pi
    x[0]=torch.linspace(-math.pi,math.pi,40,dtype=x.dtype)
    link=S.roots()
    y=polar(x)
    g=polar(11.*x)
    target=polar(5.*x)
    z=S.resolve(y,y,g,link,local=200.)
    torch.testing.assert_close(z,target,atol=2.e-13,rtol=0.)
    # At uniform root weights, the true continuation is completely
    # cancelled. Every complex measurement at the two walls is unchanged.
    e=torch.zeros_like(y)
    f=S.resolve(e,e,g,link,local=10.)
    torch.testing.assert_close(f,e,rtol=0.,atol=2.e-15)
    # Relabelling the eleven branches cannot change the weighted result.
    for shift in (1,5,9):
        u=polar(x+.242)
        v=polar(x-.413)
        a=S.resolve(u,v,g,link)
        b=S.resolve(u,v,g,link.roll(shift,1))
        torch.testing.assert_close(a,b)
        q=polar(x+2.*math.pi*shift/11.)
        dg=polar(5.*(x+2.*math.pi*shift/11.))
        torch.testing.assert_close(S.resolve(q,q,g,link,local=200.),dg)
        assert (S.moment(target-dg)>.07).all()
        torch.testing.assert_close(S.conjugate(a),S.resolve(S.conjugate(v),S.conjugate(u),
                                                          S.conjugate(g),link))
    # Endpoint tests also include the ambiguous interval at the branch cut.
    left=polar(torch.full_like(x,.34))*20.
    right=S.P.multiply(left,g)
    source=S.P.multiply(left,S.conjugate(y))
    outer=S.P.multiply(right,y)
    rot=polar(x*.6)
    h,feature=S.kernel(torch.cat([source,left,right,outer],1),"Sharp",rot,link,None)
    val=S.P.multiply(polar(x*0.+.34),S.P.multiply(target,rot))
    for a,b in zip(feature.chunk(2,-1),(val,S.P.multiply(val,y))):
        scale=S.moment(a).sqrt()
        torch.testing.assert_close(a/torch.cat([scale,scale],-1),b,atol=1.e-12,rtol=0.)
    print("eleven-root transfer, cancellation, both directions, order and branch cuts verified")


def check():
    torch.set_num_threads(1)
    torch.manual_seed(449107)
    phase()
    x=torch.randn(96,371)
    for name in ("Alias","AdaptiveRoot","Diffuse","Blind","Sharp","Vague","OneEnd"):
        net=S.Reader(x,key=name)
        loss=net.loss(x,None)
        loss.backward()
        assert all(q.grad is not None and torch.isfinite(q.grad).all() for q in net.parameters())
        another=S.Reader(None,key=name)
        another.load_state_dict(net.state_dict())
        audit_paths.audit(another,x[:,:355])
        none=torch.zeros_like(x[:,:355])
        for y in screen.predict(another,none):
            assert torch.isfinite(y).all()
        print("checked",name,flush=True)


if __name__=="__main__":
    check()
