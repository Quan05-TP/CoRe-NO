"""Discover shared response subspaces from training pairs without family labels.

Each pair consists of an original and an augmented training spectrum.
Unknown gain and delay directions need not be smooth or contiguous. When
two subspaces form a direct sum, whitening their joint scatter orthogonalizes
them. The same receiver index appears in both modalities. No test-family
index is passed to construction, routing, or polishing.
"""
from pathlib import Path
import math,time,sys
import torch
from reliability import transform
from closure import Precision,solve,subspace
from profile546 import precise,refine
from profile_calibration import infer_score
from profiles512 import sample,disparity
from probe520 import data
from effects import publish
from project521 import expand

def observed_pair(y,x):
    # Relative delay from adjacent measured cross-products. Scalar gain from
    # the relative RMS. Wrap is unique over the principal time interval.
    cross=y*x.conj()
    lag=(cross[:,:,1:]*cross[:,:,:-1].conj()).sum(-1)
    t=lag.angle()*(-2030./(2.*math.pi))
    rms=lambda a:a.abs().square().mean(-1).clamp_min(1.e-20).sqrt()
    g=(rms(y)/rms(x)).log()
    residual=disparity(y,transform(x,t,g))
    return t,g,residual

def normalize(v):
    return v/v.norm(dim=1,keepdim=True).clamp_min(1.e-10)

def scatter(z):
    C=z.double().T@z.double()/len(z)
    E,V=torch.linalg.eigh(C)
    return E.flip(0),V.flip(1)

def separate(T,G):
    # Isotropic records contribute an approximately flat tail to the angular
    # scatter; take the structured span above that empirical background.
    a,b=normalize(T.double()),normalize(G.double())
    d,U=scatter(torch.cat([a,b]))
    r=int((d>1.75*d[-8:].mean()).sum())
    assert 1<=r<31,(r,d)
    Q=U[:,:r]
    rho=((a@Q).square().sum(1)+(b@Q).square().sum(1))*.5
    choose=rho>.88
    assert choose.sum()>max(150,4*r)
    z=a[choose]
    V=Q
    # Rotate and whiten the timing union. Recover the dimension from its own
    # scatter, because gains have one redundant constant direction.
    d,U=scatter(z)
    keep=d>max(1.e-7,.0002*float(d[0]))
    V=U[:,keep]
    w=normalize((z@V)/d[keep].sqrt())
    # Nonorthogonal records share a component. Refine by repeated angular
    # connectivity, without a prescribed number of sources.
    groups=[]
    alive=torch.ones(len(w),dtype=torch.bool,device=w.device)
    while alive.any():
        ix=torch.nonzero(alive).flatten()
        if len(ix)<32:break
        anchor=w[ix[:1]]
        picked=alive&((w@anchor.T).abs().flatten()>.05)
        for _ in range(4):
            idx=torch.nonzero(picked).flatten()
            if not len(idx):break
            q=w[idx[::max(1,len(idx)//32)]]
            nxt=alive&((w@q.T).abs().amax(1)>.12)
            if torch.equal(picked,nxt):break
            picked=nxt
        assert picked.any()
        alive[picked]=False
        if picked.sum()<32:continue
        def axes(x,center=False):
            if center:x=x-x.mean(1,keepdim=True)
            e,u=scatter(x)
            valid=e>max(.000001,.0002*float(e[0]))
            return u[:,valid].T.float().contiguous()
        groups.append((axes(a[choose][picked]),axes(b[choose][picked],True)))
    groups.sort(key=lambda x:len(x[0])+len(x[1]))
    assert groups and all(0<len(A)<32 and 0<len(B)<32 for A,B in groups)
    return groups

def learn(src,aug):
    chunks=[]
    for x,y in zip(src.split(192),aug.split(192)):
        chunks.append(observed_pair(y,x))
    t,g,r=[torch.cat(v) for v in zip(*chunks)]
    mask=(r<.002)&(t.norm(dim=1)>.05)&(g.norm(dim=1)>.005)
    spaces=separate(t[mask],g[mask])
    return spaces,int(mask.sum())

def describe(spaces):
    return [(len(a),len(b),round(float(b.mean(1).abs().max()),6))for a,b in spaces]

class Orbit:
    def __init__(self,src,aug,n=160):
        groups,m=learn(src,aug)
        self.n=n
        print('learned',m,describe(groups),flush=True)
        self.groups=groups+[subspace('free',src.device)]
        self.df=[0]+[len(a)+len(b) for a,b in self.groups]
        assert self.df[-1]==63
        k=len(src)-4000
        self.warm=[Precision(src[:k],f,2.e-7)for f in (12,22,38,56)]
        self.test=Precision(src[k:],64,1.e-5)
        self.high=precise(src,n,2.e-8)

    def rank(self,y):
        low=y[:,:,:64]
        z=y.real.new_zeros(len(y),32,2)
        arrays=[z]
        for u in self.groups:
            _,t,g=solve(self.warm,low,u,(1.,1.),'gn',4)
            arrays.append(torch.stack([t,g],2))
        est=torch.stack(arrays,1)
        val=infer_score(self.test,low,est).clamp_min(1.)
        assert torch.isfinite(val).all()
        return est,val

    def improve(self,y,est,index,kind):
        u=self.groups[index-1]
        t,g=est[:,index].unbind(2)
        if kind=='initial':return t,g
        if kind=='fixed':return refine(self.high,y,u,t,g,4,1.e-5,(1.,1.))
        if kind=='flat':return refine(self.high,y,u,t,g,4,1.e-5,(.025,.35))
        if kind=='adaptive':
            # Estimate isotropic coefficient precision from the warm-start
            # energy within each fitted orthonormal basis. Bound both ends.
            dt=(len(u[0])/t.square().sum(1,keepdim=True).clamp_min(.1)).clamp(.015,1.)
            dg=(len(u[1])/(g/.08).square().sum(1,keepdim=True).clamp_min(.1)).clamp(.08,1.)
            p=refine(self.high,y,u,t,g,4,1.e-5,(.025,.35))
            amount=(1.-dt).clamp(0.,1.)
            return torch.lerp(t,p[0],amount),torch.lerp(g,p[1],1.-.55*dg)
        raise ValueError(kind)

def vote(df,val,penalty):
    q=(val/val.amin(1,keepdim=True)).log()*4096.+val.new_tensor(df)[None]*penalty
    return q.argmin(1)

def fixture():
    torch.manual_seed(3034)
    z=torch.randn(12,32,320,dtype=torch.complex64)
    t=torch.randn(12,32)*5
    g=torch.randn(12,32)*.07
    a,b,r=observed_pair(transform(z,t,g),z)
    assert (t-a).abs().max()<.0002 and (g-b).abs().max()<1.e-5 and r.max()<1.e-4
    # Two arbitrary, nonorthogonal spaces and an isotropic component.
    V=torch.randn(9,32)
    V-=V.mean(1,keepdim=True)
    def draw():
        return torch.cat([torch.randn(1100,4)@V[:4],torch.randn(1300,5)@V[4:],torch.randn(1400,32)])
    q=separate(draw(),draw())
    assert [(len(A),len(B)) for A,B in q]==[(4,4),(5,5)],describe(q)
    for (A,B),Z in zip(q,[V[:4],V[4:]]):
        assert (Z@A.T@A-Z).abs().max()<1.e-5
        assert (Z@B.T@B-Z).abs().max()<1.e-5
    print('response pair and independent subspace fixture passed',describe(q))

@torch.no_grad()
def study(root,task):
    assert task in ('sv','sm')
    torch.set_num_threads(6)
    fixture()
    t0=time.monotonic()
    z=data(root.parent,task,'train')
    source=z[:10500]
    model=Orbit(source,expand(source),160)
    print('fit',time.monotonic()-t0)
    rows=[]
    ids=torch.arange(80)+13809
    target=z[ids]
    for kind in ('smooth5','smooth2','independent2','mix','sector2','clean','echo','training'):
        y=sample(target,ids,kind,510839)
        est,val=model.rank(y)
        for method in ('initial','fixed','flat','adaptive'):
            a=[est[:,0]]
            for j,u in enumerate(model.groups,1):
                t,g=model.improve(y,est,j,method)
                a.append(torch.stack([t,g],2))
            par=torch.stack(a,1)
            for penalty in (10.,25.,45.):
                choice=vote(model.df,val,penalty)
                t,g=par[torch.arange(len(par)),choice].unbind(2)
                err=disparity(transform(y,-t,-g),target)
                assert torch.isfinite(err).all()
                counts=torch.bincount(choice,minlength=len(model.df)).tolist()
                if penalty==25.:
                    print(kind,method,round(float(err.mean()),6),round(float(err.median()),6),counts,round(time.monotonic()-t0,1))
                rows.append(dict(task=task,kind=kind,n=len(err),model=method,penalty=penalty,
                    counts='/'.join(map(str,counts)),mean=float(err.mean()),
                    median=float(err.median()),p90=float(err.quantile(.9))))
    publish(root/(task+'.csv'),rows)
if __name__=='__main__':study(Path(sys.argv[1]),sys.argv[2])
