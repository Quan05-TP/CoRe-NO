"""H308. Geometry and time structure of errors on the permitted sensors.
No interpolation, no internal responses and no fits across records."""
from pathlib import Path
from . import local307 as p
from .registry import ar,table,save
from .report69 import archive
import numpy as np,torch,sys
e=p.e
D=e.D
STAGE="probe308a"
SOURCE="24e7198cb9afa0f3acd4503905573c6d8b1b5a9733dd9cd7ef29098ae275894d"
RULES=("step2","step4","step5","exact")


def data(home,i,items=("aux","y","external","cost")):
    root=home/p.STAGE
    assert ar.stamp(root/"sealed.json")==SOURCE
    f=root/f"{i}.npz"
    out=ar.load(f,ar.get(root/"sealed.json")["files"][str(i)])
    return [torch.as_tensor(out[j],device="cuda")for j in items]


def forward(z,h,c,aux,ix,rule,edge,rate=None):
    mode=aux[ix,0,1].long().unique()
    assert len(mode)==1
    b=aux[ix,0]
    chi=b[:,3:4]if edge=="choice" else float(edge)
    coef=c[ix]@z["coeff"].T+chi*(c[ix]@z["edge"].T)
    return p.forward(z,coef,int(mode.item()),b[:,0]if rate is None else rate[ix],b[:,2],rule,
                     torch.arange(2,19,device=c.device,dtype=D),slice(None))


def profile(k,z,x,y,tag,chi,mesh,d):
    err=y-x
    scale=x.square().mean((1,2)).sqrt().clamp_min(1.e-16)
    # Aggregate diagnostics only, no cross-record regression.
    rv=err/scale[:,None,None]
    rows=[]
    use=d>1.e-6
    cut=d[use].quantile(.68)
    group=torch.arange(388,device=x.device)
    masks={"outer":use&(d<cut),"inner":d>=cut,"boundary":~use}
    masks.update({f"band{j}":use&(d>=u)&(d<v)for j,(u,v)in enumerate(zip([0,.02,.05,.1,.15,.25,.35],[.02,.05,.1,.15,.25,.35,2]))})
    common=dict(panel=k,mesh=mesh,rule=tag,chi=chi)
    for name,idx in masks.items():
        if not idx.any():continue
        r=rv[:,:,idx]
        t=x[:,:,idx]
        t=t/scale[:,None,None]
        for i in (0,1,2,3,5,7,8):
            v=r[:,i]
            a=t[:,i]
            dlt=r[:,i]-r[:,i-1]if i else r[:,i]
            rms=v.square().mean(0).sqrt()
            md=v.abs().median(dim=0).values
            rows.append(dict(**common,band=name,t=i+2,sites=int(idx.sum()),rms=float(v.square().mean().sqrt()),
                  corr=float((a*v).sum()/a.norm().clamp_min(1.e-21)/v.norm().clamp_min(1.e-21)),
                  drift=float(dlt.square().mean().sqrt()),middle=float(rms.median()),maximum=float(rms.max()),
                  sparse=float(md.quantile(.90)/md.quantile(.10).clamp_min(1.e-15))))
    return rows


@torch.no_grad()
def run(root,home,i):
    k,mesh=e.a.JOBS[i]
    h,q,z,c,info,raw=e.read(home,i)
    torch.backends.cuda.matmul.allow_tf32=False
    d=p.wall(k,z["xy"])[:388]
    x=h[:,36:].reshape(-1,10,388)[:,1:]
    u=data(home,i,("aux",))[0]
    rows=[];selection=[];spatial=[]
    T=e.a.m.tick()
    for rule in RULES:
        idx=4*p.RULES.index(rule)+3
        aux=u[:,idx]
        for chi in ("choice","0","1"):
            ys=x.new_empty(x.shape)
            for law in (0,1):
                active=torch.where(info[:,9]==law)[0]
                if not len(active):continue
                for ix in active.split(96):
                    ys[ix]=forward(z,h,c,aux,ix,rule,chi)[:,:9,:388]
            rows+=profile(k,z,x,ys,rule,chi,mesh,d)
            if chi=="choice":
                use=d>d.quantile(.68)
                err=ys-x
                rms=err[:,:,use].square().mean((1,2)).sqrt()
                den=x[:,:,use].square().mean((1,2)).sqrt()
                rel=rms/den.clamp_min(1.e-15)
                selection.append(dict(panel=k,mesh=mesh,rule=rule,
                      median=float(rel.median()),p90=float(rel.quantile(.90)),p99=float(rel.quantile(.99)),
                      choose=float((aux[:,0,3]==1).double().mean()),
                      one=float(rel[aux[:,0,3]==1].median())if bool((aux[:,0,3]==1).any())else -1.,
                      zero=float(rel[aux[:,0,3]==0].median())if bool((aux[:,0,3]==0).any())else -1.))
                if mesh=="consistent":
                    dist=p.wall(k,z["xy"])[:388]
                    theta=torch.atan2(z["xy"][:388,1]-.5,z["xy"][:388,0]-.5)
                    denom=x.square().mean((1,2)).sqrt()[:,None,None].clamp_min(1.e-15)
                    rms=(err/denom).square().mean(0).sqrt()
                    fields=torch.stack([dist,theta,x.abs().amax((0,1)),*rms],1).cpu().numpy()
                    for j,v in enumerate(fields):
                        spatial.append(dict(panel=k,rule=rule,j=j,distance=v[0],angle=v[1],active=int(v[2]>1.e-8),
                                            **{f"e{r+2}":v[r+3]for r in range(9)}))
        print(k,mesh,rule,round(e.a.m.tick()-T,2),flush=True)
    ar.put(root/f"{i}.json",dict(rows=rows,selection=selection,spatial=spatial,input=SOURCE,seconds=e.a.m.tick()-T))
    print("end",i,flush=True)


def seal(root,home):
    out=[ar.get(root/f"{i}.json")for i in range(8)]
    assert all(v["input"]==SOURCE for v in out)
    names=[]
    for field in ("rows","selection","spatial"):
        f=field+".csv"
        table(root/f,[row for v in out for row in v[field]])
        names.append(f)
    for t in out[:2]:
        for x in t["selection"]:print(x["panel"],x["rule"],*(round(x[j],8)for j in ("median","p90","p99","choose","one","zero")))
    archive(home,root,names,"pack308_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
