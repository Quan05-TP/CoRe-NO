"""Profile discrete clocks away from boundary interference, H307.

All fits use one record's permitted exterior only. All candidates operate on
the full discretization in native coordinates. Profiles share no fitted
parameters across records, query ages are independently estimated.
"""
from pathlib import Path
import numpy as np,torch,sys
from . import evolve306 as e
from .registry import ar,table,save
from .report69 import archive
D=e.D
STAGE="local307a"
RULES=("exact","step1","step2","step3","step4","step5","step6","step8","step10","step16",
       "mid1","mid2","mid5","mid10","mid20","fraction","theta","optimal","twostep","startup")
MODES=("all","inner","shield","robust")
FIELDS=("rate","law","init","boundary","active","held","slope","prospective","all","local","bias",
        "age","gap","late","hist","packet","slopeLate","edgeFraction","median","p90")
HORIZON=tuple(range(13,19))


def wall(k,xy):
    if k=="Disk":return (1.-(xy-.5).norm(dim=-1)).clamp_min(0.)
    assert k=="Elbow"
    corner=(.5-xy).clamp_min(0.).norm(dim=-1)
    return torch.minimum(corner,torch.minimum(xy,1.-xy).amin(-1)).clamp_min(0.)


def evolve(lam,r,law,rule,t):
    # Dispersion choices depend on the inferred temporal family.
    x=r[:,None,None]*(lam.sqrt() if law else lam)[None,None]
    u=t[:,:,None]
    if rule=="exact":
        return (x*u).cos() if law else (-x*u).exp()
    if rule.startswith("step")or rule.startswith("mid"):
        n=int(rule[4:]if rule.startswith("step")else rule[3:])
        y=x/n
        if law:
            # Symmetric central recurrence (stable zone) and average acceleration.
            # Outside the stable zone explicitly flag the candidate, do not
            # continue a potentially unbounded recurrence.
            arg=2.*((.5*y).atan()if rule.startswith("mid")else(.5*y).clamp_max(.9999999).asin())
            return (u*n*arg).cos()
        if rule.startswith("step"):return (-u*n*y.log1p()).exp()
        return ((1.-.5*y)/(1.+.5*y)).pow((u*n).round())
    if law:
        # Generalized centered oscillation with differing start-up or dispersion.
        alpha,offset,damp={"fraction":(1./12.,0.,0.),"theta":(.125,0.,0.),"optimal":(.1666666667,0.,0.),
                           "twostep":(0.,.5,0.),"startup":(0.,-.5,0.)}[rule]
        d=x/5.
        angle=2.*(.5*d/(1.+alpha*d.square()).sqrt()).clamp_max(.99999).asin()
        return ((u*5+offset)*angle).cos()/(offset*angle).cos().clamp_min(.01)
    # Rational approximations with the same nominal duration.
    if rule=="twostep":return (-u*2*(x*.5).log1p()-.5*(x*.5).log1p()).exp()
    if rule=="startup":return (-u*2*(x*.5).log1p()+.5*(x*.5).log1p()).exp()
    a={"fraction":1.5,"theta":2.5,"optimal":3.5}[rule]
    return (-u*a*(x/a).log1p()).exp()


def forward(z,beta,law,r,off,rule,frames,ids):
    t=frames[None]-1.+off[:,None]
    arg=evolve(z["rate"],r,law,rule,t)
    return (arg*beta[:,None])@z["projection"][ids].T


def gates(d,r,t,law):
    # A taper. This is not a theorem of finite speed for a dense FE inverse.
    # Use a clearance threshold commensurate with the inferred reach.
    b=(r[:,None]*t[None]).clamp_min(1.e-12)
    reach=b*1.35 if law else 3.2*b.sqrt()
    avail=d>1.e-6
    half=d[avail].median()
    cut=torch.minimum(reach,d[avail].quantile(.73))
    deep=d[None,None]>=cut[:,:,None]
    return torch.stack([avail[None,None].expand_as(deep),(d>=half)[None,None].expand_as(deep),deep,deep],1)


def fit(z,dist,x,coef,law,rule,init,state):
    n=len(x)
    count=len(MODES)
    steps=x.new_tensor([2.,3.,4.,5.,6.,7.,8.])
    ok=torch.arange(388,device=x.device)%4!=2
    w=gates(dist[:388],init,steps-1.,law)&ok
    beta=coef.repeat_interleave(count,0)
    offset=state[:,3].repeat_interleave(count,0)
    rates=init[:,None].repeat(1,count)
    scale=x.square().mean((1,2))[:,None,None,None].clamp_min(1.e-18)
    def act(v):
        return forward(z,beta,law,v.flatten(),offset,rule,steps,slice(388)).reshape(n,count,7,388)
    for it in range(6):
        y=act(rates)
        err=x[:,None,:7]-y
        grad=(act(rates*1.00001)-y)*1.e5
        scale0=max(2.e-5,.025*(.2**it))
        weight=w.double()
        weight[:,3]=weight[:,3]/(err[:,3].square()/scale[:,0]+scale0**2).sqrt()
        ratio=(weight*err*grad).sum((2,3))/(weight*grad.square()).sum((2,3)).clamp_min(1.e-24)
        rates*=1.+ratio.clamp(-.05,.05)
    return rates


def curve(q,obs,d):
    # Sensor mask is invariant over candidate horizons within each request.
    allow=d>1.e-6
    inner=d>=d[allow].quantile(.55)
    def measure(use):
        mask=torch.cat([use[:9],use,use])
        diff=obs[:,None]-q[:,:,None]
        step=diff[...,42:]-diff[...,9:42]
        late=(q[...,42:]-q[...,9:42])[:,:,None]
        r=diff[...,mask].norm(dim=-1)/q[:,:,None,mask].norm(dim=-1).clamp_min(1.e-14)
        s=step[...,use].norm(dim=-1)/late[...,use].norm(dim=-1).clamp_min(1.e-14)
        return r,s
    inner_level,slope=measure(inner)
    level,full_slope=measure(allow)
    value=.9*inner_level+.1*slope
    return value,level,full_slope


def evaluate(k,z,h,q,c,raw,rule,law):
    n=len(h)
    s=len(MODES)
    idx=torch.arange(n*s,device=h.device)
    dist=wall(k,z["xy"])
    state=e.best(raw,law)
    init=state[:,5]
    coef=c@z["coeff"].T+state[:,6:7]*(c@z["edge"].T)
    x=h[:,36:].reshape(n,10,388)[:,1:]
    rates=fit(z,dist,x,coef,law,rule,init,state)
    off=state[:,3].repeat_interleave(s,0)
    steps=torch.arange(2,19,device=h.device,dtype=D)
    out=forward(z,coef.repeat_interleave(s,0),law,rates.flatten(),off,rule,steps,slice(None))
    data=x.repeat_interleave(s,0)
    err=out[:,:9,:388]-data
    deep=(dist[:388]>=dist[:388].quantile(.68))
    val=(torch.arange(388,device=h.device)%4==2)&deep
    use=(dist[:388]>1.e-6)
    rms=lambda a:a.square().mean((1,2)).sqrt().clamp_min(1.e-20)
    def residual(mask,span=slice(None),diff=False):
        a,b=err[:,span,mask],data[:,span,mask]
        if diff:a,b=a.diff(dim=1),b.diff(dim=1)
        return rms(a)/rms(b)
    hold=residual(val,slice(7,9))
    slope=residual(val,slice(5,9),True)
    future=residual(deep,slice(7,9))
    alllevel=residual(use)
    local=residual(deep)
    globalErr=err.norm(dim=1)[:,use]/data.norm(dim=1)[:,use].clamp_min(1.e-14)
    med=globalErr.median(dim=1).values
    tail=globalErr.quantile(.90,dim=1)
    bias=err[:,:,deep].mean((1,2))/rms(data[:,:,deep])
    age=torch.arange(13,19,device=h.device)-2
    packet=torch.cat([out[:,age-2,388:397],out[:,age-1,388:421],out[:,age,388:421]],2)
    yy=out[:,age,421:]-out[:,age-1,421:]
    target=q.repeat_interleave(s,0)
    cost,level,trend=curve(target,packet,dist[388:421])
    top=cost.sort(dim=2)
    first=top.indices[:,:,0]
    ix=(idx[:,None],torch.arange(2,device=h.device),first)
    margin=top.values[:,:,1]-top.values[:,:,0]
    active=state[:,6].repeat_interleave(s,0)
    stable=off*0+1.
    if law and rule.startswith("step"):
        stable=(rates.flatten()*z["rate"].max().sqrt()/int(rule[4:])<2.).double()
    cols=[rates.flatten(),off*0+law,off,active,stable,hold,slope,future,alllevel,local,bias,
          first+13,margin,cost[ix],residual(deep&~val,slice(7)),level[ix],trend[ix],
          residual(use&~deep),med,tail]
    aux=torch.stack([r[:,None].expand(-1,2)if r.ndim==1 else r for r in cols],2)
    # Compress a common set of diagnostic coordinates. Keep all six late
    # hypotheses and all native target contrasts in fp64.
    return aux.reshape(n,s,2,-1),yy.reshape(n,s,6,16),packet.reshape(n,s,6,75),cost.reshape(n,s,2,6)


@torch.no_grad()
def run(root,home,i):
    k,mesh=e.a.JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,z,c,info,raw=e.read(home,i)
    t=e.a.m.tick()
    vals=[];rows=[]
    for rule in RULES:
        group=[]
        ids=[]
        for law in (0,1):
            sel=torch.where(info[:,9]==law)[0]
            if not len(sel):continue
            for ix in sel.split(80):
                d=evaluate(k,z,h[ix],q[ix],c[ix],raw[ix],rule,law)
                group.append(d)
                ids.append(ix)
        order=torch.cat(ids).argsort()
        one=tuple(torch.cat(u)[order] for u in zip(*group))
        assert all(t.isfinite().all()for t in one)
        for j,mask in enumerate(MODES):
            median=one[0][:,j].reshape(-1,len(FIELDS)).median(dim=0).values.tolist()
            rows.append(dict(panel=k,mesh=mesh,rule=rule,mask=mask,idx=len(rows),**dict(zip(FIELDS,median))))
        vals.append(one)
        print(i,rule,*(round(rows[-1][j],9)for j in ("rate","held","slope","late")),round(e.a.m.tick()-t,2),flush=True)
    arrays={name:torch.cat(u,1).cpu().numpy() for name,u in zip(("aux","y","external","cost"),zip(*vals))}
    seconds=e.a.m.tick()-t
    f=root/f"{i}.npz"
    sha=save(f,**arrays)
    ar.put(f.with_suffix(".json"),dict(panel=k,mesh=mesh,input=e.a.INPUT,source=e.SCAN,sha=sha,
                     seconds=seconds,complete=e.a.m.tick()-t,rows=rows))
    print("end",i,flush=True)


def seal(root,home):
    rows=[];times=[];files={}
    for i in range(8):
        f=root/f"{i}.npz"
        meta=ar.get(f.with_suffix(".json"))
        assert (meta["input"],meta["source"],meta["sha"])==(e.a.INPUT,e.SCAN,ar.stamp(f))
        rows+=meta.pop("rows")
        times.append(meta)
        files[str(i)]=meta["sha"]
    table(root/"profile.csv",rows)
    table(root/"times.csv",times)
    for k in e.a.m.g.PANELS:
        for field in ("held","slope","late","all","local"):
            a=min((v for v in rows if v["panel"]==k and v["active"]==1),key=lambda q:q[field])
            print(k,field,a["mesh"],a["rule"],a["mask"],*(round(a[t],9)for t in ("rate","held","slope","late","all","local")))
    ar.put(root/"sealed.json",dict(input=e.a.INPUT,source=e.SCAN,files=files,fields=FIELDS,modes=MODES,rules=RULES))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["profile.csv","times.csv","sealed.json"],"pack307_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
