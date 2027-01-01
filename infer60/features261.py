"""H261. Phase and proxy augmented features for the anonymous 64x64 task.

Both requests are independent. This reader sees no clock, dataset, law,
row identifier, IC class, platform, stride or target.
"""
import torch,numpy as np,sys
from pathlib import Path
from functools import lru_cache
from . import bank247 as a,bank248 as b,schur248 as r,cross243 as w
from . import layout74 as layout,bank252 as anchor,bank258 as proxy,bank260 as phase
from .design80 import ctr,rms
from .registry import ar,save,table
from .report69 import archive
D=torch.double
STAGE="features261a"
TYPES=(*a.BRANCHES,*proxy.BRANCHES,*phase.BRANCHES,*b.BRANCHES)
CHOICES=([14*i+j for i in range(5) for j in (0,3,4,9)],
       [0,2,5,10,11,14,15,17,20,29],
       [0,1,2,3,4,5,6,7,8,9,10,12,17],
       [0,1,2,3,4,6,7,8,10,13,15],
       [0,1,4,8,12,14,16,18,20,24,28,30,32],
       [0,1,2,3,4,5,7,10,11,12,13,16],
       [0,1,2,3,5,8,9,10,11,12,13,14,15,16],
       [0,2,4,6,7,9,12,14,15,21,22,24,27,28,29,30,31,32,33,34,35,36,37])
NAMES=tuple(key+"_"+lab[j]for key,lab,ids in zip(TYPES,a.NAMES+proxy.NAMES+phase.NAMES+b.NAMES,CHOICES)for j in ids)
M=len(NAMES)
assert len(set(NAMES))==M and M==116 and NAMES[-1]=="delay_Null"
E=1.e-12


def log(x):return x.abs().clamp_min(1.e-10).log().clamp(-17.,15.)
def mag(x):return rms(ctr(x)).clamp_min(1.e-10)
def cat(z):return torch.cat(z,-1)
def dot(x,y):return (ctr(x)*ctr(y)).mean(-1)/(mag(x)*mag(y))
def pair(z):return torch.stack(z,-1)
def flip(x):return torch.sign(x)*(1.+x.abs()).log()


@lru_cache(None)
def slots(dev):
    a=w.details(dev,64)
    ids,lo,hi,loc=a[:4]
    assert a[4].shape==(437,437)
    # Small spatial variograms and anisotropy. All differences involve
    # simultaneous measured readings of a single case only.
    xy=torch.stack((loc//64,loc%64),1)
    xy=(xy[:,None]-xy[None]+32)%64-32
    taps=[torch.where((xy[...,0]==x)&(xy[...,1]==y)) for x,y in
        ((1,0),(0,1),(1,1),(2,0),(0,2),(3,0),(0,3),(4,4),(8,0),(0,8),(16,0),(0,16))]
    return ids,lo,hi,[v for v in taps if len(v[0])]


def summary(h,q):
    ids,lo,hi,taps=slots(h.device)
    u=h[:,ids].double()
    d=u.diff(dim=1)
    last=q[...,lo].double()
    y=q[...,hi].double()-last
    back=last[:,:,:9]-q[:,:,:9].double()
    state=mag(last)
    s=mag(y)
    pilot=mag(back)
    scale=s+.025*rms(y)+.0001*mag(d[:,-1:])+.000001*state
    x0=mag(u)
    x1=mag(d)
    px=mag(u[:,-1:])
    py=mag(d[:,-1:])
    uc=ctr(u)/x0[:,:,None]
    dc=ctr(d)/x1[:,:,None]
    # All four translated patches contribute five measured changes.
    past,pseudo=layout.gather(h,14)
    inc=past[:,:,0,hi].double()-past[:,:,0,lo].double()
    V=ctr(pseudo)@r.dct(h.device).T
    pastscale=mag(inc)
    spatial=V/pastscale[:,:,None]
    coeff=spatial.square().mean(1).sqrt()
    summaries=[log(x0/px),log(x1/py),dot(u[:,:-1],u[:,1:]),dot(d[:,:-1],d[:,1:]),
         dot(d,u[:,:-1]),log(coeff),log(mag(pseudo)/pastscale),
         log(mag(u-u.mean(1,True))/px),log((u.mean(-1)-u.mean((1,2))[:,None])/px)]
    for v in (uc,dc):
        for m,k in taps:
            diff=v[:,:,m]-v[:,:,k]
            summaries.append(pair([log(rms(diff[:,-1])),log(rms(diff.flatten(1)))]))
        summaries.append(pair([v.abs().amax((1,2)),v.abs().pow(3).mean((1,2)),v.pow(3).mean((1,2))]))
    z=cat(summaries)
    common=z[:,None].expand(-1,q.size(1),-1)
    features=pair([log(pilot/s),log(s/state),log(pilot/state),log(s/py),log(state/px),
        log((y.mean(-1).abs()+E)/s),dot(y[:,:,:9],back),dot(y,last),dot(last[:,:,:9],back),
        log(mag(y[:,:,:9]-back)/s),log(mag(y[:,:,:9])/s),log(mag(y[:,:,9:])/s),
        log(mag(d[:,-1:])/mag(u[:,-1:])).expand_as(s),log(state),log(s),
        log((last.mean(-1).abs()+E)/state),log(mag(last[:,:,:9])/state),log(mag(last[:,:,9:])/state)])
    if h.dtype==torch.float32:
        precision=2.**-23
    else:precision=2.**-52
    floor=precision*(last.abs().amax(-1)+1.e-10)
    extra=cat([common,features,log(floor/scale)[...,None]])
    # Pass the complete standardized recordings as a common skip input.
    hscale=mag(h.double())
    hh=(ctr(h.double())/hscale[:,None])[:,None].expand(-1,last.size(1),-1)
    cur=cat([ctr(last)/state[...,None],ctr(y)/s[...,None],ctr(back)/pilot[...,None]])
    # Per-block means and scales complete the affine coordinates of the
    # early and late channels without accessing the other query.
    ex=pair([hscale[:,None].expand_as(s),h.double().mean(1)[:,None].expand_as(s),
             state,last.mean(-1),s,y.mean(-1),pilot,back.mean(-1)])
    raw=cat([hh,cur,flip(ex)])
    return scale,extra,raw,coeff,py


def extract(h,q,x):
    scale,ep,raw,coef,last=summary(h,q)
    z=[]
    features=[]
    valid=[]
    dct=r.dct(h.device)
    for k,idx in zip(TYPES,CHOICES):
        item=x[k]
        v=item["pred"][:,:,idx].double()
        t=item["info"].double()
        if k=="analytic":t=t[:,:,[j//14 for j in idx]]
        elif k in ("joint","lift","delay"):t=t[:,:,idx]
        else:t=t[:,:,None].expand(-1,-1,len(idx),-1)
        base=ctr(v)@dct.T/scale[:,:,None,None]
        power=rms(ctr(v))/scale[:,:,None]
        cap=(1.5/power.clamp_min(E)).clamp_max(1.)
        relative=(base*cap[...,None])
        validity=item["valid"][:,None,None].expand_as(power)
        # Every baseline receives the same amplitude limits. Raw pre-cap
        # values are also retained independently as external controls.
        if k=="delay":
            sd=t[...,16:31]
            rem=t[...,31:46]
            t=t[...,:16]
        else:
            sd=rem=torch.ones_like(base)
        count=26-t.size(3)
        assert count>=0
        typ=flip(t)
        signed=torch.sign(t)*log(t)
        stat=cat([torch.nn.functional.pad(typ,(0,count)),torch.nn.functional.pad(signed,(0,count))])
        aux=pair([log(power),log(rms(v)/scale[:,:,None]),cap,log(rms(ctr(v))/last[:,:,None])])
        features.append(cat([stat,aux,log(sd),log(rem)]))
        z.append(relative)
        valid.append(validity)
    v,t,m=torch.cat(z,2),torch.cat(features,2),torch.cat(valid,2)
    m=m.clone()
    m[:,:,-1]=True
    v[:,:,-1]=0.
    spread=(v.square().sum(3)+E).sqrt()
    unit=v/spread[...,None]
    good=m.double()
    count=good.sum(-1,True)
    mean=lambda z:(z*good[...,None]).sum(2)/count
    pooled=mean(v)
    phase=mean(unit)
    donor=mean(v.square()).clamp_min(E).sqrt()
    signedoverlap=(unit*phase[:,:,None]).sum(-1)
    norm=lambda z:torch.linalg.vector_norm(z,dim=-1)
    geometry=pair([log(spread),signedoverlap,log(norm(v-pooled[:,:,None])),log(norm(v-v.median(2).values[:,:,None]))])
    t=cat([t,geometry,v,unit,log(v.abs()/donor[:,:,None])])
    ep=cat([ep,pooled,phase,log(donor)])
    out=dict(z=v,x=t,g=ep,r=raw,m=m,scale=scale,coef=coef[:,None].expand(-1,2,-1))
    for name,V in out.items():assert V.isfinite().all(),name
    return {name:V.flatten(0,1).contiguous()for name,V in out.items()}


def file(root,k,i):return root/f"{k}_{i}.npz"


def input_part(home,k,i,module):
    name=module.path(home/module.STAGE,k,i)
    tag=name.with_suffix(".json")
    v=ar.get(tag)
    assert v["development"]==a.SHA and v["reserve"]==a.d.KEY
    doc={"files":{name.name:dict(sha=v["sha"],metadata=ar.stamp(tag))}}
    return module.read(home,k,i,doc),ar.stamp(tag)


@torch.no_grad()
def run(root,home,i):
    import time
    a.d.b.timecheck()
    tick=lambda:a.d.b.clock("cuda")
    # Training and evaluation rows are disjoint by entire simulation.
    for ix,(k,_) in enumerate(a.panels(i)):
        f=file(root,k,i)
        t=f.with_suffix(".json")
        if t.exists():
            assert ar.stamp(f)==ar.get(t)["sha"]
            continue
        for _ in range(1000):
            if all(m.path(home/m.STAGE,k,i).with_suffix(".json").exists()for m in (a,b,anchor,proxy,phase)):break
            time.sleep(3.)
        h,q=a.source(home,k,i)
        xa,s0=input_part(home,k,i,a)
        xb,s1=input_part(home,k,i,b)
        xc,s2=input_part(home,k,i,anchor)
        xd,s3=input_part(home,k,i,proxy)
        xe,s4=input_part(home,k,i,phase)
        x={**xa,**xb,**xc,**xd,**xe}
        start=tick()
        v=extract(h,q,x)
        sec=tick()-start
        # The source record and all its coexisting proposals are swapped
        # together. Separate solver checks exercise the raw observation path.
        test=0.
        if ix in (0,1,32,37,73):
            small=lambda z:z[:3].flip(1)
            alt={key:{j:small(z)if j!="valid"else z[:3] for j,z in part.items()}for key,part in x.items()}
            post=extract(h[:3],small(q),alt)
            for name in v:
                one=post[name].view(3,2,-1).flip(1)
                two=v[name][:6].view(3,2,-1)
                diff=(one.double()-two.double()).abs()/(1.+two.double().abs())
                test=max(test,float(diff.max()))
            assert test<1.e-6,test
        sha=save(f,**{key:(t if key in ("scale","m")else t.float()).cpu().numpy()for key,t in v.items()})
        ar.put(t,dict(sha=sha,panel=k,index=i,n=len(h),fields={key:list(t.shape[1:])for key,t in v.items()},
                tags=[s0,s1,s2,s3,s4],seconds=sec,swap=test))
        print("done",k,i,ix,sec,test,flush=True)
    print("end",i,flush=True)


def seal(root,home):
    stats=[]
    parents=[]
    import time
    for m in (a,b,anchor,proxy,phase):
        f=home/m.STAGE/"sealed.json"
        for _ in range(500):
            if f.exists():break
            time.sleep(2.)
        parents.append(ar.stamp(f))
    files={}
    for i in range(8):
        for k,_ in a.panels(i):
            fn=file(root,k,i)
            tag=fn.with_suffix(".json")
            r0=ar.get(tag)
            assert (r0["panel"],r0["index"],r0["sha"])==(k,i,ar.stamp(fn))
            for m,tag0 in zip((a,b,anchor,proxy,phase),r0["tags"]):
                assert tag0==ar.stamp(m.path(home/m.STAGE,k,i).with_suffix(".json"))
            files[fn.name]=dict(sha=r0["sha"],metadata=ar.stamp(tag))
            stats.append({name:r0[name]for name in ("panel","index","n","seconds","swap")})
    table(root/"stats.csv",stats)
    ar.put(root/"sealed.json",dict(parents=parents,names=NAMES,files=files,fields=r0["fields"]))
    print("locked",ar.stamp(root/"sealed.json"),"swap",max(v["swap"]for v in stats),"fields",r0["fields"])
    archive(home,root,["stats.csv","sealed.json"],"pack261_")


def read(home,k,i,doc=None):
    fn=file(home/STAGE,k,i)
    if doc is None:
        assert k.startswith("Dev")
        v=ar.load(fn,ar.get(fn.with_suffix(".json"))["sha"])
    else:
        v,tag=a.f.p.z.checked(fn,doc["files"][fn.name])
        assert (tag["panel"],tag["index"])==(k,i)and tuple(doc["names"])==NAMES
    return {name:torch.as_tensor(t,device="cuda")for name,t in v.items()}


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
