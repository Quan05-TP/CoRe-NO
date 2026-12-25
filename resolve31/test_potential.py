"""Verifiable properties of the action-space potential on synthetic cases."""
import torch
from . import potential as Q,atlas


def test_loss():
    gen=torch.Generator().manual_seed(7735)
    rand=lambda *d:torch.randn(*d,generator=gen,dtype=torch.double)
    n,k,m,d=13,79,10,16
    fields=rand(n*k,m,d)
    fields[:,6]=fields[:,0]
    fields[:,7]=0.
    targets=rand(n*k,d)+fields[:,0]*.6+fields[:,1]*.3
    G=Q.gram(fields,targets).reshape(n,k,m+1,m+1)
    H=Q.upper(G)
    assert torch.allclose(Q.expand(H,m+1),G,rtol=1.e-13,atol=1.e-14)
    wt=rand(n,k).softmax(1)
    u=rand(n,m)
    a=torch.cat([u,torch.ones_like(u[:,:1])],1)
    guess=(u[:,None,None]@fields.reshape(n,k,m,d))[:,:,0]
    truth=targets.view(n,k,d)
    scale=d**-.5
    exact=Q.norm(truth-guess)*scale
    quad=(a[:,None,None]@G@a[:,None,:,None])[:,:,0,0].sqrt()
    assert torch.allclose(exact,quad,rtol=1.e-10,atol=1.e-12)
    reg=rand(n,1).abs()*.012+.016
    tbl=Q.summary(G,wt,u,reg,.012)
    assert torch.allclose(tbl[:,0],(wt*(Q.norm(truth)*scale-exact)).sum(1))
    assert torch.allclose(tbl[:,1],(wt*Q.norm(guess)*scale).sum(1))
    # Every orthogonal change of basis may differ across source states.
    R=torch.linalg.qr(rand(n*k,d,d)).Q
    rot=Q.gram(fields@R,(targets[:,None]@R)[:,0]).reshape_as(G)
    assert torch.allclose(rot,G,rtol=1.e-11,atol=1.e-12)
    # The majorants decrease the objective even at rank deficiency.
    last=None
    for count in (0,1,3,6,12,24,48):
        b,tab=Q.solve(H,wt,reg,m,count)
        assert torch.isfinite(b).all()
        assert (b[:,7]==0).all()
        assert torch.allclose(b[:,0],b[:,6])
        assert (tab[:,4]<=tab[:,5]+1.e-10).all()
        if last is not None:
            assert (tab[:,4]<=last[:,4]+1.e-10).all()
            assert (last[:,4]-tab[:,4]<=last[:,6]+1.e-10).all()
        last=tab
    assert tab[:,6].amax()<1.e-12
    assert (tab[:,0]>=0).all()
    assert torch.allclose(tab[:,2]*(tab[:,0]+tab[:,1]),tab[:,0])
    print("potential verified",float((quad-exact).abs().max()),float(tab[:,6].amax()))


def test_memory():
    x=atlas.oscillator(299,"cpu",7321).double()
    bank=atlas.prepare(x[:199,:75],x[:199,75:])
    z=x[199:,:75]
    f=atlas.collect(z,bank,13)
    assert torch.allclose(f,atlas.collect(z,bank,64))
    t=atlas.collect(-1.6*z+.932,bank,19)
    assert torch.allclose(-1.6*f[:,:32],t[:,:32],rtol=1.e-6,atol=1.e-8)
    assert torch.allclose(f[:,32:],t[:,32:],rtol=1.e-6,atol=1.e-8)
    print("memory verified",len(z))


if __name__=="__main__":
    torch.set_num_threads(1)
    test_loss()
    test_memory()
