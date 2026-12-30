"""Paired, stratum-preserving bootstrap for the three-action comparison."""
from pathlib import Path
from itertools import product
from collections import defaultdict
import sys
import numpy as np,torch
from . import score77 as s,transfer77 as tr,store77 as db,compare77 as c
from .registry import ar,save,table,TICKS,SLOTS
from .report import read
from .report69 import archive
from reach53.budget import configure

SEED=7736604
N=10000
B=9
VIEWS=("paid","decision","joint","Dense","Along0","Along1")
ROOT="summary77"


def ladders(group):
    return tuple(product(TICKS,(14,4),(1,)))


def series(group,p,d):return d


def data(home,group,key,t,g,d,balanced=True):
    docs=s.reports(home,group,key)
    root=tr.folder(home,group,"score")
    for name in db.NAMES[group]:
        p=t+"_"+db.label(name,series(group,name,d),g)
        def row(i):return ar.load(root/str(i)/(p+".npz"),docs[i]["files"][p])
        runs=[row(i)for i in SLOTS]
        assert all(np.array_equal(v["target"],runs[0]["target"])for v in runs)
        def byunit(v):
            assert len(v)==db.UNITS[name]
            if name=="Vortex"and balanced:
                # Pairing is known before seeing outcomes. Preserve both
                # halves, even if their purchased packets prove different.
                return np.concatenate([.5*(v[:40]+v[40:80]),v[80:]])
            return v
        yield {k:np.stack([byunit(u[k])for u in runs])for k in runs[0]}


def draws(group,count=N,balanced=True):
    rng=np.random.default_rng(SEED)
    seeds=np.concatenate([np.full((1,8),.125),np.eye(8),rng.multinomial(8,[.125]*8,count)/8.])
    units=[]
    for name in db.NAMES[group]:
        if name=="Drop":
            # One joint block contains both Weber regimes at both Mach
            # values. Resample five entire droplet-count settings.
            assert db.UNITS[name]==20
            block=rng.multinomial(5,[.2]*5,count).repeat(4,axis=1)
        else:
            n=80
            block=rng.multinomial(n,[1./n]*n,count)
            if not balanced:block=np.concatenate([block[:,:40],block],1)
        units.append(np.vstack([np.ones((B,block.shape[1])),block]))
    return seeds,units


def names(view):
    if view=="joint":return tuple(x+"+"+y for x,y in product(c.READERS,c.ACTIONS))
    if view=="decision":return c.ACTIONS+c.RANDOM
    return c.READERS


def selection(view):
    ns=names(view)
    comp={"Envelope":ns[1:]}
    if view=="joint":
        comp["Paired"]=tuple(x+"+"+y for x,y in product(c.train.MODELS,c.ORDERS))[1:]
        comp["FixedLayout"]=tuple(x+"+"+y for x,y in product(c.READERS,c.l.LAYOUTS))
        comp["Prior"]=tuple(x+"+"+y for x,y in product(c.old.READERS,c.old.ACTIONS))
        refs=tuple(c.NEW[0]+"+"+k for k in (*c.l.LAYOUTS,*c.ORDERS[1:],"GlobalLaw"))+tuple(
             k+"+"+c.ORDERS[0]for k in ("H53","AKR","Trace","Recover","BlendHalf","Measured","DriftFit","NoRecord77","NoShift","Isotropic"))+(
              "BlendHalf+GlobalLaw","BlendHalf+Along0","BlendHalf+Along1","BlendHalf+Dense","BlendHalf+Resolve",
              "BlendHalf+Design","BlendHalf+Optimistic","H53+GlobalLaw","AKR+GlobalLaw",
              "Trace+GlobalLaw","Blend+GlobalLaw","Measured+GlobalLaw","Stratum+Along0","Stratum+Along1","Stratum+Dense","Stratum+Optimistic",
              "Stratum+Design","Stratum+GlobalLaw","Revisit+Resolve","Revisit+Dense","Revisit+Along0","Revisit+Along1","Revisit+Optimistic",
              "Blend+Design","Measured+LocalLaw","Ambient+Exterior","H53+Resolve",
              "AKR+Resolve","Trace+Resolve","Recover+Price","Average+Along1","Median+Along0",
              "Recover+Dense","Recover+Known","Recover+Affine","Spectrum+Price",
              "NoTime+Price","NoPast+Price","Broad+Price","H53+Price","Trace+Price",
              "AKR+Price","Signed+Value","H53+Dense","AKR+Dense","Trace+Dense","Shared+Direction","Quarter+Along0",
              "Replace+Direction","Shared+Along0","Signed+Direction","Signed+Dense","Signed+Fixed")
    elif view=="decision":
        comp["Paired"]=c.ORDERS[1:]
        comp["Prior"]=c.old.ACTIONS+c.RANDOM
        comp["FixedLayout"]=c.l.LAYOUTS
        refs=ns[1:]
    else:
        comp["Paired"]=c.train.MODELS[1:]
        comp["Prior"]=c.old.READERS
        refs=ns[1:]
    for k in refs:comp["Vs"+k]=(k,)
    return {k:[ns.index(z)for z in vals]for k,vals in comp.items()}


def average(x):return torch.cat((x.mean(dim=0,keepdim=True),x),0)


def scores(seeds,units,trials,view,device):
    def cuda(z):return torch.as_tensor(np.ascontiguousarray(z),device=device,dtype=torch.double)
    coef=cuda(seeds)
    out=[]
    for weights,inpt in zip(units,trials):
        w=cuda(weights)
        d=w@cuda(inpt["target"][0])
        assert d.min()>0
        if view=="decision":candidate=inpt["decision"]
        elif view=="joint":candidate=inpt["grid"].reshape(8,w.size(1),-1,2)
        else:
            j=0 if view=="paid"else c.ACTIONS.index(view)
            candidate=inpt["grid"][:,:,:,j]
        M=(coef[:,:,None]*w[:,None,:]).flatten(1)
        form=cuda(candidate.reshape(len(M[0]),-1))
        pred=(M@form).reshape(len(M),len(names(view)),2)
        if view=="decision":
            def apply(z):return w@cuda(z.swapaxes(0,1).reshape(w.size(1),-1))
            f=apply(inpt["fixed"]).view(len(w),8,3,2)
            v=apply(inpt["frequency"]).view(len(w),8,3)
            rate=v/v.sum(-1,True)
            pred[:,names(view).index("Matched")]=(coef[:,:,None,None]*rate[:,:,:,None]*f).sum((1,2))
        pred=pred/d[:,None]
        assert pred.isfinite().all()and pred.min()>=0
        expected=candidate.sum(1)/inpt["target"].sum(1)[:,None]
        if view=="decision":
            # The matched control must use the *same* empirical weights
            # for its layout frequencies as the loss it is paired with.
            rates=inpt["frequency"].sum(1)
            rates=rates/rates.sum(1,keepdims=True)
            val=(inpt["fixed"].sum(1)*rates[...,None]).sum(1)
            expected[:,names(view).index("Matched")]=val/inpt["target"].sum(1)
        np.testing.assert_allclose(pred[1:B].cpu().numpy(),expected,atol=2.e-11,rtol=2.e-9)
        out.append(pred)
    return average(torch.stack(out))


def evaluate(group,trials,view,seeds,units,device,ctx):
    names0=names(view)
    panels=("Mean",)+db.NAMES[group]
    result=scores(seeds,units,trials,view,device)
    summary=result[:,:B].cpu().numpy()
    point=summary[:,0]
    pred=result[:,:,0].cpu().numpy()
    effects=[]
    raw=[]
    rank=[]
    def compare(key,labels,other):
        assert (other>0.).all()
        gain=100.*(1.-pred[:,:,0]/other[:,:,0])
        ratio=pred[:,:,1]/other[:,:,1]
        lo,hi=np.quantile(gain[:,B:],[.025,.975],axis=1)
        a,b=np.quantile(ratio[:,B:],[.025,.975],axis=1)
        for j,panel in enumerate(panels):
            core=dict(ctx,panel=panel,view=view,subject=names0[0],reference=key)
            effects.append(dict(core,winner=labels[j,0],winner_full=labels[j,1],
                center=pred[j,0,0],rival=other[j,0,0],gain=gain[j,0],low=lo[j],high=hi[j],
                wins=int((gain[j,1:B]>0).sum()),full=pred[j,0,1],other_full=other[j,0,1],
                ratio=ratio[j,0],ratio_low=a[j],ratio_high=b[j]))
            if view in VIEWS[:3]:
                raw.extend(dict(core,slot=i,center=pred[j,i+1,0],rival=other[j,i+1,0],
                    gain=gain[j,i+1],ratio=ratio[j,i+1])for i in SLOTS)
    for name,b in selection(view).items():
        labels=np.asarray(names0,dtype=object)[np.asarray(b)[point[:,b].argmin(1)]]
        other=result[:,:,b[0]] if len(b)==1 else result.index_select(2,torch.as_tensor(b,device=device)).amin(2)
        a=other.cpu().numpy().copy()
        if name in ("Envelope","Paired","Prior"):
            compare(name+"Single",labels.copy(),a.copy())
            a[0]=a[1:].mean(0)
            labels[0]=[" | ".join(labels[1:,i])for i in range(2)]
        compare(name,labels,a)
    for j,panel in enumerate(panels):
        ordered=np.argsort(point[j,:,0],kind="stable")
        for pos,k in enumerate(ordered):
            rank.append(dict(ctx,panel=panel,view=view,method=names0[k],rank=pos+1,
                        center=point[j,k,0],full=point[j,k,1],sd=summary[j,1:,k,0].std(ddof=1)))
    return dict(effects=effects,seeds=raw,ranks=rank)


def run(home,group,key,i):
    configure()
    assert torch.cuda.device_count()==1
    docs=s.reports(home,group,key)
    files={}
    root=home/ROOT/group/str(i)
    seeds,units=draws(group)
    # For the numerical study split view groups across otherwise idle lanes.
    jobs=list(ladders(group))
    t,g,d=jobs[i%len(jobs)]
    views=VIEWS if len(jobs)==8 else VIEWS[i//4::2]
    records=list(data(home,group,key,t,g,d))
    for view in views:
        ctx=dict(group=group,clock=t,gap=g,rate="Native"if d==1 else "Sparse")
        out=evaluate(group,records,view,seeds,units,"cuda",ctx)
        if view in VIEWS[:3]:
            raw=list(data(home,group,key,t,g,d,False))
            alternative=evaluate(group,raw,view,*draws(group,balanced=False),"cuda",ctx)
            out["raw"]=alternative["effects"]
        for k,v in out.items():
            if not v:continue
            f=root/(view+"_"+k+".csv")
            table(f,v)
            files[f.name]=ar.stamp(f)
        print("complete",i,t,g,d,view,flush=True)
    ar.put(root/"proof.json",dict(slot=i,key=key,files=files,group=group,draws=N,seed=SEED))
    print("end",i,flush=True)


def collect(home,group,key):
    root=home/ROOT/group
    tables=defaultdict(list)
    for i in SLOTS:
        doc=ar.get(root/str(i)/"proof.json")
        assert (doc["slot"],doc["key"],doc["draws"],doc["group"],doc["seed"])==(i,key,N,group,SEED)
        for name,sha in doc["files"].items():
            k=Path(name).stem.split("_")[-1]
            tables[k].extend(read(root/str(i)/name,sha))
    assert len(tables["ranks"])==len(ladders(group))*(len(db.NAMES[group])+1)*sum(len(names(v))for v in VIEWS)
    for name,rows in tables.items():table(root/(name+".csv"),rows)
    for r in tables["effects"]:
        if r["panel"]=="Mean"and r["view"]in VIEWS[:3]and r["rate"]=="Native"and r["gap"]=="14"and r["reference"]=="Envelope":
            print(r["clock"],r["view"],r["center"],r["winner"],r["gain"],r["low"],r["high"],flush=True)
    print("end",group,"stats",flush=True)


if __name__=="__main__":
    job,i,path,group,key=sys.argv[1:]
    if i=="collect":collect(Path(path),group,key)
    else:run(Path(path),group,key,int(i))
