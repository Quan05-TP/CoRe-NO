"""Run the algebra and data-flow checks on the compute hosts, with no GPU."""
import torch
from types import SimpleNamespace
from orbit550 import fixture,learn,describe
from evidence551 import filtered,restore,select_model,refine_decision
from profile546 import precise
from closure import subspace
from project521 import expand

def test():
    torch.set_num_threads(3)
    fixture()
    torch.manual_seed(11112)
    src=torch.randn(4200,32,320,dtype=torch.complex64)
    z=expand(src)
    for j in (2,4):
        ids=torch.arange(len(src))%4!=j
        basis,n=learn(src[ids],z[ids])
        print('fixture',j,n,describe(basis))
        assert [(len(a),len(b))for a,b in basis]==[(4,3),(6,6)]
    del src,z
    # Check that selection is invariant to rowwise rescaling away from the
    # numerical energy floor. Test teacher-free recovery of identity rows.
    val=torch.tensor([[1.,1.,1.,1.],[10.,1.,2.,1.],[10.,10.,1.,1.],[10.,10.,10.,1.]])
    df=[0,7,12,63]
    w=select_model(None,val,df)
    assert torch.equal(w,torch.arange(4))
    assert torch.equal(w,select_model(None,val*torch.arange(4,8)[:,None],df))
    v=torch.randn(4,32,20,dtype=torch.complex64)
    model=SimpleNamespace(high=precise(torch.randn(280,32,5,dtype=torch.complex64),5,.001))
    est=torch.randn(4,4,32,2)*.01
    est[:,0]=0.
    sets=basis+[subspace('free',v.device)]
    p=refine_decision(model,v,est,w,sets)
    assert torch.equal(p[0],est[0,0])and torch.equal(p[3],est[3,3])
    assert torch.isfinite(p).all()
    q=restore(v,p,v*.6,torch.zeros(4))
    assert torch.equal(q[0],v[0])
    assert torch.allclose(restore(v,p,v*.6,torch.ones(4)),v*.6,atol=1.e-6)
    print('three supported timing actions, identity, transfer bounds passed')
if __name__=='__main__':test()
