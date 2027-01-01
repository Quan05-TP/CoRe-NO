"""H228. Use an independent request to produce an augmented bank.

Reuse H217's representation for the 16 common candidates. No secondary
query, previous request result or test answer enters this module.
"""
from . import panel217 as p,predict215 as sol,dev212 as d,geometry220 as g
from . import oblique223 as o,spectrum226 as k
from .design80 import ctr,rms
from .registry import ar
import torch,numpy as np
import torch.nn.functional as F


def build(q,x,clipped=False):
    data=p.panel(q,x)
    u,y,ok,s,a=data
    if not clipped and "frozen"in x:
        y[:,:,p.LEG]=x["frozen"]["pred"][:,:,0]
        u[:,:,p.LEG,5]=(rms(ctr(x["frozen"]["pred"][:,:,2]-y[:,:,p.LEG]))/s).clamp_min(1.e-8).log()
    # Avoid using a zero level when the frozen contrast wins. This surrogate
    # is compared to a shared level in the full-increment analysis.
    raw=lambda v:v.flatten(0,1)
    extra={}
    for name,index,source in (("flux",o,"oblique"),("time",k,"spectral")):
        t=x[source]
        live=t["valid"][:,None].expand_as(s)
        extra[name]=raw(t["pred"])
        extra[name+"_info"]=raw(t["info"])
        extra[name+"_ok"]=live.flatten()
    extra["legacy"]=raw(x["frozen"]["pred"][:,:,0])if "frozen" in x else raw(y[:,:,p.LEG]*0.)
    extra["moving"]=raw(x["nonlinear"]["pred"])
    extra["other"]=raw(x["kernel"]["pred"])
    extra["sharp"]=raw(x["fine"]["pred"])
    extra["unbound"]=raw(x["analytic"]["pred"][:,:,4*len(d.l.VIEW)+3])
    return p.flatten(data),extra


def load_dev(home,j,x,corrected):
    if corrected:
        for name in sol.KINDS:
            files=[sol.path(home/sol.ROOT,"dev"+str(j),i,name)for i in range(8)]
            parts=[ar.load(f,ar.get(f.with_suffix(".json"))["sha"])for f in files]
            data={}
            n=sum(len(z["valid"])for z in parts)
            for key in parts[0]:
                v=np.empty((n,*parts[0][key].shape[1:]),dtype=parts[0][key].dtype)
                for i,a in enumerate(parts):v[i::8]=a[key]
                data[key]=torch.as_tensor(v,device="cuda")
            x[name]=data
    for name,stage in (("oblique","dev225a"),("spectral","dev227a")):
        with np.load(home/stage/f"out{j}.npz",allow_pickle=False)as file:
            x[name]={v:torch.as_tensor(file[v],device="cuda")for v in file.files}
    return x


def dataset(home,corrected=True):
    bank=[]
    ex=[]
    for j,label,q,x,y in d.gather(home):
        if j==7:continue
        a,t=build(q,load_dev(home,j,x,corrected))
        bank.append((*a,y.flatten(0,1).double(),torch.full((len(q)*2,),j,device=q.device)))
        ex.append(t)
    z=tuple(torch.cat(v)for v in zip(*bank))
    assert len(z[0])==2816
    return z[:5],z[5],z[6],{k:torch.cat([v[k]for v in ex])for k in ex[0]}


@torch.no_grad()
def compose(data,extra,nets):
    # An evidence test for a specialized alternative with adjustable drift.
    u,y,m,s,ep=data
    flux=extra["flux"]
    g0=lambda name:extra["flux_info"][:,o.INFO.index(name)]
    active=extra["flux_ok"]&(g0("age")>1.)
    odd=.15*g0("prior")+g0("hold")+.15*g0("pair")+.12*g0("cv")+.5*g0("uncert")
    # A guard for systematic misspecification. A guard based only on a
    # candidate's own reported uncertainty can be spuriously confident.
    cov=g.guard(data)
    phy=cov[:,:p.K].masked_fill(~m[:,:p.K],1.e7).amin(1).exp()
    bound=torch.minimum(phy,cov[:,p.K].exp())
    tiny=lambda x:x.clamp_min(1.e-8)
    chance=(1.+(odd/tiny(.75*bound)).pow(4)+(g0("prior")/.18).pow(6)).reciprocal()*active
    a=lambda key:extra["time_info"][:,k.INFO.index(key)]
    base=extra["other"][:,25]
    avg=extra["other"][:,0]
    estimates=extra["time"]
    lag=estimates[:,0]
    regular=estimates[:,19]
    t=.3*lag+.7*regular
    # Admission to explicit transport is decided via measurements, with a
    # conservative estimate for rough systems when all laws are rejected.
    values,names,weights,diagnostics=g.combine(data,nets,True)
    get=lambda name:values[:,names.index(name)]
    take=lambda x,y,f:x+(y-x)*f[:,None]
    scale=lambda w:s*w
    rough=(phy/tiny(cov[:,p.K].exp())).pow(2.8)
    vague=(rough/(1.+rough)).clamp(0.,1.)
    trusted=chance
    # Interpolate only among estimates at the same target geometry.
    present=extra["time_ok"].double()
    rel=(1.+(a("cv")/tiny(ep[:,6].exp())).square()).reciprocal()*present
    smooth=take(base,avg,.8*ep[:,9].exp().clamp(0.,1.))
    pooled=take(smooth,t,.5*rel)
    recovered=get("Intersection")
    r=take(recovered,pooled,vague)
    narrow=extra["legacy"]
    clipped=ctr(narrow)*(.9*s/rms(ctr(narrow))).clamp_max(1.)[:,None]+narrow.mean(-1,True)
    predicted=take(r,flux[:,0],trusted)
    other=take(get("Agreement"),pooled,vague)
    no_cov=take(get("Sharp"),pooled,vague)
    estimate=take(get("Physics"),pooled,vague)
    f=take(predicted,other,.25*(1.-trusted))
    basic=take(recovered,base,vague)
    dose=take(get("Active"),base,vague)
    agree=take(get("Boundary"),flux[:,0],trusted)
    harder=take(get("MinPhysical"),pooled,vague)
    clean=take(r,flux[:,1],trusted)
    hard=take(recovered,pooled,(vague>.5).double())
    stop=take(get("Margin"),avg,vague)
    # Ground-truth-free recovery radius. Use the screening rule with a
    # conservative additive displacement term for any final correction.
    info=diagnostics
    radius=info[:,0]+rms(ctr(predicted-recovered))/s
    cert=radius*s
    v={
      "Screened":predicted,"RawDirection":r,"Uncertain":take(predicted,lag,.3*vague),
      "Physical":take(estimate,flux[:,0],trusted),"Lower":take(no_cov,flux[:,0],trusted),
      "Dominant":take(harder,flux[:,0],trusted),"Guarded":take(other,flux[:,0],trusted),
      "Averaged":f,"StrictClock":clean,"FullBoundary":agree,"Fallback":take(basic,flux[:,0],trusted),
      "NoDynamics":pooled,"NoTime":base,"NoModel":get("Rough"),"NoMix":take(hard,flux[:,0],(trusted>.5).double()),
      "KernelStart":take(stop,flux[:,0],trusted),"RawRisk":take(dose,flux[:,0],trusted),
      "NoSelect":recovered,"Separate":take(get("Sharp"),flux[:,0],trusted),
      "Clip":predicted+(clipped-narrow)*(weights[:,names.index("Intersection"),p.LEG]*(1.-vague)*(1.-trusted))[:,None],
      "NoSpace":take(recovered,flux[:,0],trusted),"HistoryOnly":lag,"OnlyDirect":get("Direct"),
      "OnlyRank":get("Rank"),"LowTrust":take(get("Direct"),base,vague),
      "Ranked":take(get("Rank"),flux[:,0],trusted),"DirectAdapt":take(get("Direct"),flux[:,0],trusted),
      "Null":predicted*0.,"Reversed":-predicted}
    # Replace repeated predictions with the originals in the complete table.
    v={key:val for key,val in v.items()if key not in ("NoSelect","NoModel","NoTime","OnlyRank","OnlyDirect","HistoryOnly")}
    trace=torch.stack((cert,radius,vague,rel,trusted,odd,phy,bound,info[:,0],info[:,1],info[:,2],
                       s,rms(ctr(predicted)),rms(ctr(base)),active.double()),1)
    full=torch.cat((values,torch.stack(list(v.values()),1)),1)
    assert full.isfinite().all()and trace.isfinite().all()
    return full,(*names,*v),trace
