"""Estimate the room for signed amplitude adaptation on past data only."""
from pathlib import Path
import sys,time,numpy as np,torch
from . import dev141 as d,fore149 as f,score150 as s,report150 as r
from .design80 import rms,ctr,dot
from .registry import ar,save,table
from .report69 import archive

OLD="11eff0a4f7fe9592c2df9bf67b0d5c0b9c45b212a0354121d1de3d32f522a076"
NAMES=("H53","Trace","AKR","Kriging","Aniso","Smooth","LocalAxis","Heavy","Short","Long","Wiener","Wide","OnlyPast","NoHistory","Saturated")
ROOT="audit155a"


def views(home,i,device):
    yield from d.rows(home,i,device)
    net=d.b.frozen.p.anchor(home,i,device)
    for p,g in f.common.plans():
        h,q=d.b.observed(home,p,g,device)
        traces,_=f.common.common(home,p,g,device)
        path=f.cache.file(home/f.cache.ROOT,p,g)
        meta=ar.get(path.with_suffix(".json"))
        assert meta["key"]==d.b.NEW and (meta["panel"],meta["gap"])==(p,g)
        k=torch.as_tensor(ar.load(path,meta["sha"])["k"],device=device)
        a=d.b.valid_h53(net,h,q,g)
        y=torch.as_tensor(s.response(home,p,g),device=device)
        yield p,g,(h,q,a,ctr(traces.double()),ctr(k.double())),ctr(y.double())


def collect(prior,traces,bank):
    return ctr(torch.stack([prior if k=="H53"else
         traces[:,:,d.b.CLASSES.index(k)]if k in d.b.CLASSES else
         bank[:,:,d.b.kr.NAMES.index(k)]for k in NAMES],2))


def amp(x,y,weights,eta=0.,low=-2.,high=3.,steps=24,base=1.):
    # The right derivative at an exact fit is the predicted length.
    # x and y are B x N x K x D and weights are B x Q x N.
    xy=dot(x,y)
    xx=dot(x,x)
    yy=dot(y,y)
    a=torch.zeros_like(weights@xy)+low
    b=torch.zeros_like(a)+high
    for _ in range(steps):
        t=.5*(a+b)
        v=t[:,:,None]*xx[:,None]-xy[:,None]
        dist=(t[:,:,None]*(v-xy[:,None])+yy[:,None]).clamp_min(0.).sqrt()
        der=torch.where(dist>1.e-15,v/dist.clamp_min(1.e-15),xx[:,None].sqrt())
        opt=(weights[...,None]*der).sum(2)+eta*(t-base)
        a,b=torch.where(opt<0,t,a),torch.where(opt<0,b,t)
    return (a+b)*.5


def history(h,q,g,z):
    frames,y=d.b.l.gather(h,g)
    packet=torch.cat((frames[:,:,0],q),1)
    c,p,v,mag=f.lens.measure(packet,g)
    scale=mag.clamp_min(1.e-26)
    x=z[:,:20]/scale[:,:20,None,None]
    y=ctr(y)[:,:,None]/scale[:,:20,None,None]
    n,t=len(h),q.size(1)
    full=x.new_ones((n,1,20))*.05
    w=amp(x,y,full)
    energy=rms(y).mean(1)[:,None]
    reg=.09*energy
    s=amp(x,y,full,reg,low=0.,high=2.)
    m=amp(x,y,full,reg,low=0.,high=2.,base=0.)
    k=(rms(x-y).sum(1)/rms(y).sum(1).clamp_min(1.e-20))
    return w,s,m,k


@torch.no_grad()
def run(root,home,i,total):
    torch.set_num_threads(1)
    rec=[]
    clock=time.monotonic()
    for j,(p,g,(h,q,pr,tr,bank),y) in enumerate(views(home,0,"cpu")):
        if j%total!=i:continue
        z=collect(pr,tr,bank)
        w,t,m,proxy=history(h,q,g,z)
        raw=z[:,20:]
        goal=y[:,:,None]
        def score(z):return (rms(z-goal).sum(1)/rms(y).sum().clamp_min(1.e-25))
        one=amp(raw,goal,raw.new_ones((len(y),1,y.size(1))),low=-8.,high=8.)
        opt=dot(goal,raw)/dot(raw,raw).clamp_min(1.e-60)
        options=dict(raw=raw,global_fit=w[...,None]*raw,strong=t[...,None]*raw,zero=m[...,None]*raw,
                  oracle_case=one[...,None]*raw,oracle_cap=opt.clamp(0.,2.)[...,None]*raw,
                  oracle_signed=opt[...,None]*raw)
        cols={k:score(v).sum(0)for k,v in options.items()}
        id=proxy.argmin(-1)
        route=torch.arange(len(h))
        best=score(raw)[route,id].sum().item()
        for a,name in enumerate(NAMES):
            rec.append(dict(panel=p,gap=g,method=name,n=len(h),proxy_winner=best,
                 history=proxy[:,a].mean().item(),corrected=w[:,0,a].median().item(),
                 target=one[:,0,a].median().item(),**{k:v[a].item()for k,v in cols.items()}))
        print(p,g,round(clock*-1+time.monotonic(),2),flush=True)
    table(root/f"lane{i}.csv",rec)
    print("end",i,flush=True)


def summary(root,home,total):
    rows=[v for j in range(total)for v in r.read(root/f"lane{j}.csv")]
    assert len(rows)==16*2*len(NAMES)
    table(root/"audit.csv",rows)
    for p in ("Wake","Layer","Vort","Ood","Thermal","Scatter","Vortex","Arena","Elastic","Drop"):
        values=[x for x in rows if x["panel"]==p and x["gap"]=="14"]
        def show(k):
            v=min(values,key=lambda r:float(r[k]))
            return v["method"]+" "+str(round(float(v[k]),5))
        print(p,round(float(values[0]["proxy_winner"]),4),*(show(k)for k in ("raw","global_fit","strong","oracle_case","oracle_cap","oracle_signed")))
    archive(home,root,["audit.csv"],"pack155_")


if __name__=="__main__":
    name,path,idx,n=sys.argv[1:]
    if idx=="summary":summary(Path(name),Path(path),int(n))
    else:run(Path(name),Path(path),int(idx),int(n))
