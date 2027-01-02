"""Local and global BP feature tests on artificial arrays only."""
import torch
from imaging525 import loss
from arcs543 import Context,MODES,ArcTransform,factory

def test():
    torch.set_num_threads(2)
    torch.manual_seed(521914)
    x=.08*torch.randn(2,256,256)
    y=.09*torch.randn_like(x)
    c=.05*torch.randn(2,3,256,256)
    for name in MODES:
        n=Context(name,8,1)
        m=loss(n,x,c,y,.005,.0003)[0]
        m.backward()
        assert torch.isfinite(m)
        for w,p in n.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(),w
        with torch.no_grad():
            a=n(x,c)[0]
            assert torch.equal(a,n(x,c,1-y)[0])
            if name=='pure-arc':assert torch.equal(a,n(x,c+1.)[0])
            if hasattr(n,'arc')and isinstance(n.arc,ArcTransform):
                assert n.arc.depth.grad.abs().sum()>0. and n.arc.bias.grad.abs().sum()>0.
                pts,weight,rev=n.arc.coordinates()
                assert pts.shape==(20,192,128,2) and rev.shape==(20,96,96,2)
                assert torch.isfinite(pts).all() and weight.min()>0.
                assert (rev[...,1]>=-1.).all()and(rev[...,1]<=1.).all()
                assert torch.isfinite(n.arc(torch.zeros_like(c))).all()
        print('validation',name,round(float(m),7),flush=True)
    # With zero-initialized gain head a global-only network starts from the matched stack.
    torch.manual_seed(14)
    a=factory('global',8,1)
    torch.manual_seed(14)
    b=factory('stack',8,1)
    assert torch.equal(a(x,c)[0],b(x,c)[0])
    with torch.no_grad():
        a.gain.mlp[-1].bias.fill_(.42)
        assert not torch.equal(a(x,c)[0],b(x,c)[0])
    print('gain initialization verified',flush=True)
if __name__=='__main__':test()
