"""H305. Cross the mesh, source geometry, propagation and unseen response.

No test observations. Generate one synthetic set from a different spatial
mass than used in the receiver. Shared initial coefficients for paired laws.
"""
from pathlib import Path
import torch,numpy as np,sys
from . import triage304 as a
from .registry import ar,table,save
from .report69 import archive
SOURCE="63ffce97a0a21e4ce1b194b11df8e37959766fed8e3fe59f2f041398efad11f8"
STAGE="cross305a"
D=torch.double
JOBS=tuple((k,ic,law)for k in a.m.g.PANELS for ic in ("diagonal","square")for law in a.NAMES)


def simulate(z,ic,law,seed):
    device=z["rate"].device
    g=torch.Generator(device=device).manual_seed(seed)
    n=128
    order=16 if ic=="diagonal"else 10
    w=a.columns(ic,order,device)
    m=len(w)
    # These scales and ages are hidden from the receiver.
    beta=torch.randn(n,m,device=device,dtype=D,generator=g)
    beta=beta/torch.arange(1,m+1,device=device,dtype=D).sqrt()
    age=13+torch.rand(n,6,device=device,dtype=D,generator=g).argsort(1)[:,:2]
    r=torch.rand(n,device=device,dtype=D,generator=g)
    scale=.002*(8.**r)if law=="wave"else .00002*(19.**r)
    v=beta@z["initial"][:,w].T
    # The source and instrument use the same nodes but the perturbed
    # integrator uses a rational propagator with four unreported substeps.
    lam=z["rate"]
    c=beta@z["coeff"][:,w].T
    u=z["projection"]
    out=[v,v]
    if law=="wave":rate=2.*torch.atan(scale[:,None]*lam[None].sqrt()/8.)
    else:rate=-(scale[:,None]*lam[None]/4.).log1p()
    for t in range(1,18):
        f=4*t*rate
        H=f.cos() if law=="wave"else f.exp()
        out.append((c*H)@u.T)
    x=torch.stack(out,1).float().double()
    h=torch.cat([x[:,0,:36],x[:,1:11,:388].flatten(1)],1)
    I=torch.arange(n,device=device)[:,None]
    packet=torch.cat([x[I,age-2,388:397],x[I,age-1,388:421],x[I,age,388:421]],2)
    y=x[I,age,421:]-x[I,age-1,421:]
    return h,packet,y,age,scale


def prediction(z,c,info,q):
    out=[]
    dev=c.device
    t=torch.arange(11.,18.,device=dev,dtype=D)
    for part in range(0,len(c),12):
        pref=c[part:part+12]
        state=info[part:part+12]
        # Need endpoints 11..18, accounting separately for initial duplicate.
        times=torch.arange(10.,18.,device=dev,dtype=D)
        age=state[:,8,None]+times[None]
        f=age[:,:,None]*state[:,10,None,None]
        w=z["rate"][None,None]
        rate=torch.where(state[:,9,None,None]>0,(f*w.sqrt()).cos(),(-f*w).exp())
        coef=pref@z["coeff"].T+state[:,11,None]*(pref@z["edge"].T)
        out.append((rate*coef[:,None])@z["projection"][388:].T)
    sol=torch.cat(out,0)
    pred=sol[:,2:,33:]-sol[:,1:-1,33:]
    cur=torch.cat([sol[:,:-2,:9],sol[:,1:-1,:33],sol[:,2:,:33]],2)
    ix=(q[:,:,None]-cur[:,None]).norm(dim=-1).argmin(2)
    return pred[torch.arange(len(c),device=dev)[:,None],ix],ix+13


@torch.no_grad()
def run(root,home,i):
    k,ic,law=JOBS[i]
    z=a.load(home,k,"partial",SOURCE)
    h,q,y,age,scale=simulate(z,ic,law,928+int(ic=="square"))
    dst=a.load(home,k,"consistent",SOURCE)
    start=a.m.tick()
    beta,r,mode=a.first(h,dst)
    mask=torch.arange(388,device=h.device)%4!=2
    info,out=a.sweep(dst,h,beta,r,mask)
    pred,clock=prediction(dst,beta,info,q)
    other=out[:,out[0,:,4]!=a.NAMES.index(law)]
    alt=other[torch.arange(len(h),device=h.device),other[:,:,-1].argmin(1)]
    bad,_=prediction(dst,beta,torch.cat([r,alt],1),q)
    dt=a.m.tick()-start
    cn=lambda u:u-u.mean(-1,True)
    test=lambda x,t:float((x-t).norm(dim=2).sum()/t.norm(dim=2).sum())
    result=dict(domain=k,source=ic,law=law,n=len(h),family=int((info[:,9]==a.NAMES.index(law)).sum()),
          scale=float(((info[:,10]-scale).abs()/scale).median()),step=float((info[:,8]==0).double().mean()),
          clock=float((age==clock).double().mean()),shape=test(cn(pred),cn(y)),full=test(pred,y),
          other=test(cn(bad),cn(y)),wrong=test(bad,y),seconds=dt)
    ar.put(root/f"{i}.json",result)
    print(result)
    print("end",i,flush=True)


def seal(root,home):
    rows=[ar.get(root/f"{i}.json")for i in range(8)]
    table(root/"control.csv",rows)
    print("hits",sum(r["family"]for r in rows))
    print("locked",ar.stamp(root/"control.csv"))
    archive(home,root,["control.csv"],"pack305_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
