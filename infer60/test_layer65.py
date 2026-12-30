"""Source-only tests. Includes ties, Bayes reversal, all-zero rows and pilot isolation."""
import sys
import torch
from . import layer65 as law, learn65, decision
from reach53.horizon_policy import norm,deviation
from reach53.aperture import N


def test(device):
    torch.manual_seed(590193)
    torch.set_num_threads(1)
    assert len(learn65.labels(device))==3256320
    n=384
    pow2,book=law.codebook(N+1)
    pow2,book=pow2.to(device),book.double().to(device)
    e=torch.rand(n,N+1,dtype=torch.double,device=device)
    e[:20].zero_()
    e[20:40]=1.
    e[40:55,2:5]=.7
    e[55:57]=torch.tensor([[1,2,3,4,5,2,2],[99,0,96,99,99,99,99]],device=device)
    width,j=law.intervals(e,pow2)
    q=torch.zeros(n,len(book),device=device,dtype=e.dtype).scatter_add_(1,j,width)
    assert torch.allclose(q@book,e.amax(1,True)-e,atol=1.e-14)
    assert torch.allclose(q.sum(1),e.amax(1)-e.amin(1))
    c=law.certificate(q,book)
    want=e[:,N:]-e[:,:N]
    assert torch.allclose(c[:,:N],want.relu()) and torch.allclose(c[:,N:2*N],(-want).relu())
    assert torch.allclose(c[:,-2],want.amax(1).relu()) and torch.allclose(c[:,-1],(-want).amin(1).relu())
    prior=q.sum(0,True)/q.sum()
    assert torch.allclose(law.amount(prior,book),want.sum(0,True)/q.sum())
    # One rare catastrophic error overturns the ranking by probability of winning.
    mix=.98*q[55:56]+.02*q[56:57]
    assert law.amount(mix,book).argmax().item()==1
    obs=torch.randn(n,333,device=device)
    obs[:,27]=torch.arange(n,device=device)%3
    obs[:,28]=1.
    sim=torch.randn(n,N,16,device=device)
    obs[:23,:27]=0.
    obs[:10,-16:]=0.
    sim[:10]=0.
    y=deviation(obs[:,-16:])
    z=torch.cat((obs[:,:29],(obs[:,27:28]%2),decision.outcomes(obs,sim),law.truth_column(obs)),1)
    ref=torch.cat((norm(y[:,None]-deviation(sim)),norm(y)[:,None]),1)
    assert torch.allclose(law.trace_errors(z),ref,atol=2.e-6)
    x=z[:,:29]
    for name in law.LEARN:
        net=law.factory(name).to(device)
        a,b=net.scores(x)
        assert a.shape==(n,N) and torch.isfinite(a).all() and torch.isfinite(b).all()
        v=law.objective(net,z)
        assert v.ndim==0 and torch.isfinite(v)
        v.backward()
        for k,p in net.named_parameters():
            if p.grad is not None:assert torch.isfinite(p.grad).all(),(name,k)
        if name in law.NEW:
            assert torch.isclose(law.objective(net,z[:10]),v*0.)
            inv=x.clone()
            inv[:,:27]*=-1
            assert torch.allclose(a,net.scores(inv)[0],atol=2.e-5)
            try:net.scores(z)
            except AssertionError:pass
            else:raise AssertionError("privileged columns accepted")
            if name=="NoHistory":
                inv=x.clone()
                inv[:,:18]=torch.randn_like(inv[:,:18])
                assert torch.equal(a,net.scores(inv)[0])
        print(name,sum(p.numel()for p in net.parameters()),round(float(v),5),flush=True)
    print("passed_layer65",device,flush=True)


if __name__=="__main__":
    test(sys.argv[1])
