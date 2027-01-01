"""H306. Profile effective evolution time in a common semidiscrete family.

Use only history positions to infer dynamics. Recover the query time
from a separate late packet. Include duplicate-frame and discretization
as competing hypotheses. No panel switches or per-record metadata.
"""
from pathlib import Path
import numpy as np,torch,sys
from . import triage304 as a,control305 as ctrl
from .registry import ar,table,save
from .report69 import archive
D=torch.float64
SOURCE=ctrl.SOURCE
SCAN="bc2c783572714e90608f3aee6ef80e3c50fb318ba75c4df163a188c0b7cf7674"
STAGE="fit306a"
NAMES=("continuous","theta","CN","symplectic","back","leap","visc","middle")
COMP=("flat","side","deep","band")
FIELDS=("law","init","rate","resid","diff","hold","late","age","second","margin",
        "history","prediction","outer","near","train","quantity","curvature","step")
SPECS=[(rule,mode)for rule in NAMES for mode in COMP]
AGES=tuple(range(13,19))


def read(home,i):
    k,mesh=a.JOBS[i]
    h,q=a.early.inputs(home,k,a.INPUT)
    z=a.load(home,k,mesh,SOURCE)
    root=home/a.STAGE
    assert ar.stamp(root/"sealed.json")==SCAN
    x=ar.load(root/f"{i}.npz",ar.get(root/"sealed.json")["files"][str(i)])
    val=[torch.as_tensor(x[t],device=h.device)for t in ("beta","info","full")]
    return h,q,z,*val


def model(lam,r,t,law,rule):
    # r times lam**(1/2 or 1) is phase or decay per recorded step.
    # All stencils are low-order time actions on a mesh eigenvalue.
    b=lam[None,None]
    p=r[:,None,None]
    n=5.
    t=t[:,:,None]
    x=(p*b if not law else p*b.sqrt())/n
    if not law:
        th={"continuous":0.,"CN":.5,"theta":1.,"back":1.,"leap":.55,"symplectic":.75,
            "visc":.90,"middle":.65}[rule]
        if rule=="continuous":return (-t*n*x).exp()
        # Late sign for oscillatory CN modes is kept for integer frames.
        scalar=(1.-(1.-th)*x)/(1.+th*x)
        return scalar.pow((t*n).round())
    arg=x
    decay=0.
    shift=0.
    if rule in ("CN","middle","visc"):
        arg=(.5*x).atan()*2.
        if rule=="middle":shift=.5
        if rule=="visc":decay=.05*x.square()
    if rule in ("back","theta"):
        arg=x.atan()
        decay=.5*x.square().log1p()
        if rule=="theta":shift=-.5
    if rule in ("leap","symplectic"):
        arg=2.*(.5*x).clamp(-.999,.999).asin()
        if rule=="symplectic":shift=.5
    return ((t*n+shift)*arg).cos()*(-t*n*decay).exp()


def forward(z,beta,law,rate,off,rule,lo,hi,ids):
    # Factorized measurement. Avoid materializing the full dense spacetime matrix.
    dev=beta.device
    steps=torch.arange(lo,hi,device=dev,dtype=D)
    t=steps[None]-1.+off[:,None]
    factor=model(z["rate"],rate,t,law,rule)
    return (factor*beta[:,None,:])@z["projection"][ids].T


def best(raw,law):
    d=raw[:,raw[0,:,4]==law]
    return d[torch.arange(len(raw),device=raw.device),d[:,:,-1].argmin(1)]


def region(z):
    xy=z["xy"]
    center=xy[-16:].mean(0)
    d=(xy[:388]-center).norm(dim=1)
    inside=z["projection"][:388].abs().sum(1)>0.
    # Annuli by observed radius. Complementary every-fourth site mask for
    # a forward check. Source lift uses all first-frame locations.
    valid=torch.arange(388,device=xy.device)%4==2
    med=d[inside].median()
    front=d<=d[inside].quantile(.25)
    return [inside&~valid,inside&~valid&(d>med),inside&~valid&(d<=med),
            inside&~valid&front,inside&valid,inside]


def estimate(z,H,coef,modes,rule,law,state,loops=6):
    batch=len(H)
    B=len(modes)
    dev=H.device
    rates=state[:,5,None].expand(-1,B).clone()
    offset=state[:,3,None].expand(-1,B)
    # Dense work is shared by all spatial masks. Costs in the derivative
    # solve use the same number of time slices regardless of the fit mode.
    train=torch.stack(modes).double()
    target=H[:,None,:7]
    b=coef.repeat_interleave(B,0)
    def run(r):
        return forward(z,b,law,r.flatten(),offset.flatten(),rule,2,9,slice(388)).view(batch,B,7,388)
    limit=.04
    for tick in range(loops):
        v=run(rates)
        delta=(run(rates*1.00005)-v)/.00005
        # Smooth score suppresses edge forcing and initial incompatibility.
        err=target-v
        floor=(target.square().mean((2,3),True)*.0001).clamp_min(1.e-18)
        weight=train[None,:,None]/(err.square()+floor).sqrt()
        d=(weight*delta*err).sum((2,3))/(weight*delta.square()).sum((2,3)).clamp_min(1.e-22)
        rates=rates*(1.+d.clamp(-limit,limit))
    return rates


def candidates(z,h,q,c,info,raw,rule,law):
    reg=region(z)
    ctx=h[:,36:].reshape(-1,10,388)
    target=ctx[:,1:]
    state=best(raw,law)
    coef=c@z["coeff"].T+(c@z["edge"].T)*state[:,6:7]
    factors=estimate(z,target,coef,reg[:4],rule,law,state)
    b=len(h)
    size=len(reg[:4])
    cnt=b*size
    co=coef.repeat_interleave(size,0)
    off=state[:,3].repeat_interleave(size,0)
    out=forward(z,co,law,factors.flatten(),off,rule,2,19,slice(None))
    hist=out[:,:9,:388]
    data=target.repeat_interleave(size,0)
    err=data-hist
    def rms(t):return t.square().mean((1,2)).sqrt()
    def ratio(num,den,mask=reg[5]):return rms(num[:,:,mask])/rms(den[:,:,mask]).clamp_min(1.e-14)
    value=ratio(err,data)
    delta=ratio(err.diff(dim=1),data.diff(dim=1))
    hold=ratio(err[:,7:],data[:,7:],reg[4])
    side=ratio(err,data,reg[1])
    inner=ratio(err,data,reg[2])
    train=ratio(err[:,:7],data[:,:7],reg[0])
    # At t>=2 this solver has homogeneous boundaries. Skip prescribed
    # boundary values in the discrepancy of the unknown clock.
    age=torch.arange(13,19,device=h.device)-2
    packet=torch.cat([out[:,age-2,388:397],out[:,age-1,388:421],out[:,age,388:421]],2)
    avail=z["projection"][388:421].abs().sum(1)>0
    mask=torch.cat([avail[:9],avail,avail])
    qq=q.repeat_interleave(size,0)
    dif=packet[:,None]-qq[:,:,None]
    level=dif[...,mask].norm(dim=3)/qq[:,:,None,mask].norm(dim=3).clamp_min(1.e-14)
    rel=dif[...,42:]-dif[...,9:42]
    step=qq[...,42:]-qq[...,9:42]
    gradient=rel[...,avail].norm(dim=3)/step[:,:,None,avail].norm(dim=3).clamp_min(1.e-14)
    cost=.8*level+.2*gradient
    r=cost.sort(dim=2)
    col=r.indices[:,:,0]
    y=out[:,age,421:]-out[:,age-1,421:]
    idx=torch.arange(cnt,device=h.device)[:,None]
    pred=y[idx,col]
    gap=r.values[:,:,1]-r.values[:,:,0]
    fixed=[off*0+law,off,factors.flatten(),value,delta,hold]
    score=[r.values[:,:,0],col+13,r.indices[:,:,1]+13,gap]
    chan=[v[:,None].expand(-1,2)for v in fixed]+score+[v[:,None].expand(-1,2)for v in
       (ratio(err,data,reg[4]),ratio(err[:,7:],data[:,7:]),side,inner,train,rms(hist),rms(hist.diff(dim=1)),state[:,6].repeat_interleave(size,0))]
    aux=torch.stack(chan,2)
    divert=lambda v:v.reshape(b,size,2,-1).transpose(1,2)
    return divert(pred),divert(aux),y.reshape(b,size,6,16),packet.reshape(b,size,6,75)


def block(z,h,q,c,info,raw,rule):
    # Predicted laws are read per trajectory. Grouping only batches rows
    # that selected the same equation, it never estimates shared constants.
    vals=[]
    ids=[]
    for law in (0,1):
        active=torch.where(info[:,9]==law)[0]
        if not len(active):continue
        for ix in active.split(48):
            vals.append(candidates(z,h[ix],q[ix],c[ix],info[ix],raw[ix],rule,law))
            ids.append(ix)
    order=torch.cat(ids).argsort()
    return tuple(torch.cat(u,0)[order]for u in zip(*vals))


@torch.no_grad()
def run(root,home,i):
    k,mesh=a.JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,z,c,info,raw=read(home,i)
    t=a.m.tick()
    stats=[]
    records=[]
    for name in NAMES:
        out=block(z,h,q,c,info,raw,name)
        assert all(x.isfinite().all()for x in out)and out[1].shape==(len(h),2,len(COMP),len(FIELDS))
        records.append(out)
        print(i,k,mesh,name,round(a.m.tick()-t,2),round(float(out[1][...,5].median()),7),flush=True)
    vals,fields,full,ext=[torch.cat(u,dim).cpu().numpy() for u,dim in zip(zip(*records),(2,2,1,1))]
    f=root/f"{i}.npz"
    elapsed=a.m.tick()-t
    for j,(method,mask)in enumerate(SPECS):
        z=fields[:,:,j].reshape(-1,len(FIELDS))
        summary=dict(panel=k,mesh=mesh,rule=method,mask=mask,idx=j)
        summary.update({t:np.median(z[:,jj]).item()for jj,t in enumerate(FIELDS)})
        stats.append(summary)
    sha=save(f,pred=vals,state=fields,full=full,external=ext)
    ar.put(f.with_suffix(".json"),dict(panel=k,mesh=mesh,input=a.INPUT,source=SCAN,sha=sha,seconds=elapsed,
                                      complete=a.m.tick()-t,rows=stats))
    print("end",i,flush=True)


def seal(root,home):
    rows=[];files={};runtime=[]
    for i in range(8):
        f=root/f"{i}.npz"
        meta=ar.get(f.with_suffix(".json"))
        assert (meta["source"],meta["input"],ar.stamp(f))==(SCAN,a.INPUT,meta["sha"])
        files[str(i)]=meta["sha"]
        rows+=meta.pop("rows")
        runtime.append(meta)
    table(root/"options.csv",rows)
    table(root/"times.csv",runtime)
    for k in a.m.g.PANELS:
        for key in ("hold","near","late","diff"):
            t=min([r for r in rows if r["panel"]==k],key=lambda r:r[key])
            print(k,key,t["mesh"],t["rule"],t["mask"],*(round(t[j],8)for j in ("rate","hold","near","late","diff")))
    ar.put(root/"sealed.json",dict(source=SCAN,files=files,fields=FIELDS,specs=SPECS))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["options.csv","times.csv","sealed.json"],"pack306_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
