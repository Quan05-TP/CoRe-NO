"""Independent checks of the ordered innovations law and its observability.

Use dense 160 by 160 solves on synthetic inputs only, to check the efficient
transpose solve and its variance, profile, success event, tied quadratures,
zero action and reporting-interval limit. No GPU required.
"""
import numpy as np
import torch
from . import oriented as A, observer as B, evidence as E


def matrix(net,coef,label):
    ids=net.edges.left.numpy().reshape(128,6)
    src=net.edges.right.numpy().reshape(128,6)
    val=net.edges.sgn.numpy().copy()
    if label=="NoPhase":
        val*=net.sign1.numpy()!=0.
    if label=="NoBand":
        val*=net.sign2.numpy()!=0.
    out=np.zeros((160,160))
    if label!="Diagonal":
        for i in range(len(ids)):
            for j,k in enumerate(ids[i]):
                if val[i,j]:
                    assert k//32<(i+32)//32
                    out[i+32,k]+=val[i,j]*coef[src[i,j]]
    return out


def normal(z):
    from math import erf,sqrt
    return .5+.5*np.array([erf(x/sqrt(2.))for x in z])


@torch.no_grad()
def check(mode,kind):
    torch.set_num_threads(1)
    rng=np.random.default_rng(829)
    torch.manual_seed(1354)
    net,_=B.build(mode,kind,None)
    net=net.double().eval()
    # Prevent the state-less constructor from creating a vacuous test.
    net.synchronous.weights.normal_()
    net.white.copy_(torch.eye(84))
    net.parts.normal_(std=.1)
    x=torch.randn(7,75,dtype=torch.float64)*.027
    x[::2]+=.5
    x[-2]=.52+x[-2]*.03
    x[-1]=.46
    p,q=net(x)
    prob=net.recoverable(x,p,q).numpy()
    assert np.isfinite(prob).all()and prob.min()>=0. and prob.max()<=1.
    assert not np.any(prob[-1]) and not np.any(p[-1].numpy())
    for h in (0,2,3,5):
        v,r=net(x[h:h+1])
        np.testing.assert_allclose(net.recoverable(x[h:h+1],v,r).numpy()[0],prob[h],
                                   rtol=1.e-9,atol=1.e-12)
    basis=net.chart.numpy()
    np.testing.assert_allclose(E.frame(np.eye(160)).reshape(160,160),basis.T,atol=3.e-8)
    law=net.structure(x,q).numpy()
    replay=E.reproduce(law,p.numpy()/40.)
    np.testing.assert_allclose(replay,prob,atol=2.e-7)
    z=E.frame(rng.standard_normal((len(x),160)))
    total,_,_=E.paths(z,law[:,:384])
    for i in range(3):
        for j,k in enumerate(("Full","NoPhase","NoBand","Diagonal")):
            a=matrix(net,law[i,:384],k)
            np.testing.assert_allclose(total[j][i].ravel(),a@z[i].ravel(),atol=1.e-7,rtol=3.e-7)
    print("independent NumPy probability and four forward maps",np.max(np.abs(replay-prob)))
    masks=net.measure.numpy()
    s,m,v,w,l,g=q.split((9,160,640,384,160,1),1)
    assert np.all(net.idx.numpy().reshape(5,4,2,4)[:,2]==net.idx.numpy().reshape(5,4,2,4)[:,3])
    a=net.scales.view(5,4,2,4)
    assert torch.equal(a[:,2],a[:,3])
    directions=rng.standard_normal(size=(5,160))
    sample=torch.as_tensor(directions[None,:,:])
    err=0.
    for j,k in enumerate(("Full","NoPhase","NoBand","Diagonal")):
        for i in range(3):
            t=matrix(net,w[i].numpy(),k)
            a=(np.eye(160)-t)
            np.testing.assert_allclose(np.linalg.slogdet(a),(1.,0.),atol=1.e-13)
            assert not np.any(np.linalg.matrix_power(t,5))
            v=np.diag(np.exp(l[i].numpy())*net.scales.numpy().ravel()**2)
            u=np.linalg.inv(a)
            cov=u@v@u.T
            assert np.linalg.eigvalsh(cov)[0]>0.
            if k!="Diagonal":
                b=net.influences(w[i:i+1],sample,k).numpy()[0]
                np.testing.assert_allclose(b,directions@u,atol=2.e-13,rtol=1.e-12)
            if k=="Full":
                # The independent Cholesky reconstruction fixes the hidden
                # coordinate ambiguity in the conditional covariance.
                chol=np.linalg.cholesky(cov)
                gain=np.diag(chol)
                np.testing.assert_allclose(chol/gain[None],u,atol=2.e-12,rtol=2.e-12)
                forward=net.edges.apply_edges(w[i:i+1],sample[0,:1]).numpy()[0]
                np.testing.assert_allclose(forward,(t@directions[0])[32:],atol=2.e-13)
            act=p[i].numpy()[None]*masks
            h=net.bridge(x[i:i+1]).item()
            z=x[i,net.stencil[:2].flatten()].reshape(2,-1).numpy()
            rate=40.*np.sqrt(np.square(z[0]-z[1]).mean())
            scale=h*g[i].item()+(1.-h)*rate
            physical=basis.T@cov@basis*scale**2
            denom=np.sqrt(np.diag(act@physical@act.T))
            truth=normal(.5*np.square(act).sum(1)/denom)
            err=max(err,np.abs(prob[i,5*j:5*j+5]-truth).max())
    assert err<1.e-10
    print(mode,kind,"max probability discrepancy",err)
    stencil=net.stencil.numpy()
    q=A.I.sites()[A.I.arrays()[mode]]
    coords=q[stencil]
    assert np.all(coords[:,:,:2]==coords[:1,:,:2])
    assert np.array_equal(coords[:,0,2],[0,-1,-2,-3]if net.lag==2 else [0,-1,-4,-8])
    # An input with smooth cubic expansion. Use two scales far above
    # floating-point floors. The amplitude in the local action is O(dt).
    y=q[:,0]*.01+q[:,1]*.02+.1
    phase=1.+.015*q[:,1]
    def jet(h):
        w=q[:,2]*h
        z=torch.tensor(y+(w+.23*w**2+.045*w**3)*phase)[None]
        a=A.K.statistic(z,net)[0]
        u=net.synchronous(z)
        return a.item(),u.norm().item()
    u,v=jet(.001),jet(.0005)
    assert .98<u[0]/v[0]/64.<1.02 and .98<u[1]/v[1]/2.<1.02
    print("time scaling",np.round(np.log2(np.divide(u,v)),5))


if __name__=="__main__":
    for m in A.Z.E.T.MODES:
        check(m,"Flow")
