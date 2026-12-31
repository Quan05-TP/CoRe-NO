"""Grouped test on earlier data, geometric and numerical safeguards."""
from pathlib import Path
import csv,time,sys,torch,numpy as np
from . import bessel147 as m,batch141 as b,dev141 as d
from .registry import ar,table
from .report69 import archive
from .design80 import rms,ctr


def oracle(y,a):
    z=(y*a).sum(-1)/(a*a).sum(-1).clamp_min(1.e-60)
    return z[...,None]*a


def brute(a,y):
    s=torch.linalg.vector_norm(a,dim=-1).square().mean(0).sqrt().clamp_min(1.e-30)
    x=a/s[:,None]
    c=s.clone()
    c[1:]=0.
    t=c
    for j in range(15):
        res=torch.einsum("bki,k->bi",x,t)-y
        w=(res.square().sum(-1)+1.e-6*s[0]**2).rsqrt()/len(a)
        H=torch.einsum("bki,bli,b->kl",x,x,w)+torch.eye(len(s),dtype=y.dtype)*m.LAMBDA[1]/s[0]
        q=torch.einsum("bki,bi,b->k",x,y-a[:,0],w)
        t=c+torch.linalg.solve(H,q)
    return (t-c)/s


def checks(h,q,g,a):
    h,q,a=[v[:2]for v in (h,q,a)]
    val,r=m.one(h,q,g,a)
    v,_=m.one(-2.*h,-2.*q[:,:1],g,-2.*a[:,:21])
    torch.testing.assert_close(-2.*val[:,:1],v,atol=1.e-10,rtol=2.e-6)
    phi,y=b.l.gather(h,g)
    f=m.fields(phi[:,:,0],g)
    # Spatial trend constant over time and a scalar changing in time.
    p=b.l.array(g)[0]
    bias=torch.from_numpy(p@np.array([.05,-.1,.7]))
    fd=m.fields(phi[:,:,0].double()+bias,g)
    torch.testing.assert_close(fd,f,atol=2.e-11,rtol=1.e-6)
    features=torch.cat((a[:,:20,None],f),2)
    sol=m.fit(features,ctr(y))
    mask=m.folds(h.device)[1]>0.
    ref=brute(features[0,mask],ctr(y[0,mask]))
    delta=(ref-sol[0,1,1]).abs().max()/(1.+ref.abs().max())
    assert float(delta)<1.e-5,delta
    bad=features.clone()
    bad[:,~mask]*=-20.
    bad2=y.clone()
    bad2[:,~mask]*=-3.
    test=m.fit(bad,ctr(bad2))
    torch.testing.assert_close(test[:,1],sol[:,1],atol=1.e-11,rtol=2.e-9)
    assert m.one(h*0.,q*0.,g,a*0.)[0].count_nonzero()==0
    return float(delta),float((fd-f).abs().max())


@torch.no_grad()
def run(root,home,i):
    torch.set_num_threads(1)
    start=time.perf_counter()
    lines=[]
    info=[]
    for p,g,h,q,y in b.old_rows(home,"cpu"):
        a=b.frozen.read(home/"prior119a",p,g,i)
        delta,drift=checks(h,q,g,a)
        pred,stats=m.core(h,q,g,a)
        u=oracle(y,a[:,20:])
        den=rms(y).sum()
        err=rms(y-u).sum()/den
        ref=rms(y-a[:,20:]).sum()/den
        original=rms(y-pred[:,:,1]).sum()/den
        new=rms(y-pred[:,:,0]).sum()/den
        scalar=rms(y-pred[:,:,2]).sum()/den
        assert scalar>=err-1.e-10
        diag={k:float(v.mean())for k,v in zip(m.INFO,stats.unbind(-1))}
        info.append(dict(panel=p,gap=g,slot=i,oracle=float(err),h53=float(ref),strict=float(new),
                     matched=float(original),amp=float(scalar),solver=delta,trend=drift,**diag))
        lines.extend(d.score(p,g,y,pred,m.NAMES,i))
        print(p,g,len(h),*[round(float(t),6)for t in (ref,new,original,scalar,err)],flush=True)
    table(root/f"diag{i}.csv",info)
    table(root/f"slot{i}.csv",lines)
    print("end",i,round(time.perf_counter()-start,1))


def reduce(root,home):
    def read(name):
        with (root/name).open()as f:return list(csv.DictReader(f))
    rows=sum([read(f"slot{i}.csv")for i in range(8)],[])
    info=sum([read(f"diag{i}.csv")for i in range(8)],[])
    assert len(rows)==24*8*len(m.NAMES)and len(info)==24*8
    avg=[]
    for k in m.NAMES:
        z=[]
        for category,panels in (("sim",b.dev.SIM),("public",b.dev.REAL),("challenge",b.VALID)):
            for g in b.GAPS:
                val=[float(r["error"])for r in rows if r["panel"]in panels and int(r["gap"])==g and r["method"]==k]
                assert len(val)==8*len(panels)
                z.append(round(np.mean(val),6))
                avg.append(dict(method=k,group=category,gap=g,error=np.mean(val)))
        print(k,*z)
    for p in b.dev.REAL+b.VALID:
        v=[w for w in info if w["panel"]==p and w["gap"]=="14"]
        print(p,*[round(np.mean([float(w[c])for w in v]),6)for c in ("h53","strict","matched","amp","oracle","active","requested")])
    print("checks",max(float(v["solver"])for v in info),max(float(v["trend"])for v in info))
    table(root/"mean.csv",avg)
    table(root/"full.csv",rows)
    table(root/"audit.csv",info)
    archive(home,root,["mean.csv","full.csv","audit.csv"],"pack147_")


if __name__=="__main__":
    job,home,i,*other=sys.argv[1:]
    if i=="summary":reduce(Path(job),Path(home))
    else:run(Path(job),Path(home),int(i))
