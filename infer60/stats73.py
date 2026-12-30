"""Prespecified, paired resampling of the recording's temporal quarters.

Every bootstrap includes the whole spatial array of a drawn quarter.
Neither seeds nor the 9 sites constitute independent physical systems.
The bootstrap is a within-record sensitivity check, not a population CI.
"""
import sys
from itertools import product
from pathlib import Path
import torch
import numpy as np
from reach53.budget import configure
from . import score73 as s, manifest73 as d, compare73 as c, book70 as b
from .registry import ar,table,SLOTS,TICKS
from .manifest73 import READERS,ACTIONS,FIXED,SOURCES,EXTRA
from .report import read

DRAWS=10000
SEED=733825
GAPS=(14,4)
LEVEL=("Native","Sparse")
JOBS=tuple(product(TICKS,GAPS,LEVEL))
VIEWS=("paid","decision","joint")
METHODS=VIEWS+b.NAMES
RECORDS=("Guided","Foil10umcase06","Foil5umcase04","Foil5umcase07","Foil5umcase10")
PANEL=("Mean","Guided","Foil")+RECORDS[1:]
PHYSICAL=("Guided","Foil")
ROOT="summary73a"
BASE=1+len(SLOTS)
CLAIMS=("Envelope","Paired","Legacy","Single","PairedSingle")


def names(view):
    if view=="joint":return tuple(k+"+"+j for k,j in product(READERS,ACTIONS))
    if view=="decision":return ACTIONS+EXTRA
    assert view=="paid"or view in b.NAMES
    return READERS


def groups(view):
    allnames=names(view)
    opts=dict(Envelope=tuple(x for x in allnames[1:]if x!="Oracle"))
    if view=="joint":
        opts["Paired"]=tuple(x+"+"+y for x,y in product(c.PAIRED,c.POLICIES))[1:]
        opts["Legacy"]=tuple(x+"+"+y for x,y in product(d.prev.READERS,d.prev.ACTIONS))
        opts["Fixed"]=tuple(x+"+"+ACTIONS[k]for x in READERS for k in FIXED)
        refs=("H72Projection+H72Contrast","Tangent+RegretField","OldSelfScale+OldDense",
              "OldAKR+OldBack","OldTrace+OldBack","H73Gain+H73Experiment","H73NoRecord+H73Pilot","H73NoLaw+H73Direct")
    elif view=="decision":
        opts["Paired"]=c.POLICIES[1:]
        opts["Legacy"]=d.prev.ACTIONS
        opts["Fixed"]=tuple(ACTIONS[k]for k in FIXED)
        refs=(*c.SELECT[1:],"H72Contrast","RegretField","OldLowNoise","OldLowEnergy",
              *EXTRA[:-1])
    else:
        opts["Paired"]=c.PAIRED[1:]
        opts["Legacy"]=d.prev.READERS
        refs=(*c.NEW[1:],"H72Projection","H72NoPast","H72NoSpectrum","H72NoAudit",
              "Tangent","NoPast","OldSelfScale","OldGradient","OldNoDispersion","OldUnconditional",
              "OldAKR","OldTrace","OldTraceJ0","OldZero","OldKriging","OldSHRED","OldSenseiver",
              "OldDeepONet","OldMaskedFNO","OldWaveSet","OldMeanShell","OldScreened","OldScoreField")
    for k in refs:opts[k]=(k,)
    assert len(allnames)==len(set(allnames))
    assert set.union(*(set(x)for x in opts.values()))<=set(opts["Envelope"])
    return opts


def draws(count=DRAWS):
    rng=np.random.default_rng(SEED)
    sample=rng.multinomial(8,[.125]*8,count)/8.
    seeds=np.concatenate((np.full((1,8),.125),np.eye(8),sample))
    blocks=np.concatenate((np.ones((BASE,5,4)),rng.multinomial(4,[.25]*4,(count,5))))
    assert seeds.shape==(BASE+count,8) and blocks.shape==(BASE+count,5,4)
    return seeds,blocks


def records(home,keys):
    assert len(keys)==3
    archive={}
    for src,key in zip(SOURCES,keys):
        book=s.packs(home,src,key)[0]
        for k,r in book.items():
            level=LEVEL[int(r["stride"]!=1)]
            identity=(r["name"],level,r["gap"])
            assert identity not in archive
            archive[identity]=(src,key,k,r)
    assert set(archive)==set(product(RECORDS,LEVEL,GAPS))
    return archive


def bundle(home,t,meta):
    src,key,k,r=meta
    vals=[s.packed(home,src,i,t,k,key)for i in SLOTS]
    assert all(np.array_equal(x["target"],vals[0]["target"])for x in vals)
    ids=np.array([a[0]for a in r["locations"]])
    assert set(ids)==set(range(4))
    def collect(v):
        assert v.shape[0]==len(ids)
        return np.stack([v[ids==j].sum(0)for j in range(4)])
    return {k:np.stack([collect(x[k])for x in vals])for k in vals[0]}


def matrix(v,view):
    if view=="joint":return v["grid"].reshape(8,4,-1,2)
    if view=="decision":return v["decision"]
    j=0 if view=="paid"else FIXED[b.NAMES.index(view)]
    return v["grid"][:,:,:,j]


def features(raw,view,seeds,blocks,device):
    def to(x):return torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.double)
    s,w=to(seeds),to(blocks)
    target=w@to(raw["target"][0])
    if not (target>0.).all():raise ArithmeticError("zero amplitude quarter in resampling")
    v=matrix(raw,view)
    assert v.shape==(8,4,len(names(view)),2)
    design=(s[:,:,None]*w[:,None]).reshape(len(s),-1)
    # Combine the eight paired seeds and the four quarter-level sums.
    if view=="decision":
        rate=(w@to(raw["frequency"].transpose(1,0,2).reshape(4,-1))).view(-1,8,6)
        prob=rate/rate.sum(-1,True)
        fixed=(w@to(raw["fixed"].transpose(1,0,2,3).reshape(4,-1))).view(-1,8,6,2)
        mixed=(s[:,:,None,None]*prob[:,:,:,None]*fixed).sum((1,2))
    else:mixed=None
    return design,to(v.reshape(32,-1)),target,mixed


def panel(z):
    foil=z[1:].mean(0,True)
    return torch.cat(((z[:1]+foil)*.5,z[:1],foil,z[1:]),0)


def build(features,view,n,device):
    # Compute bounded slices of the 34,185 combinations.
    size=len(names(view))
    out=torch.empty(len(features),n,size,2,device=device,dtype=torch.double)
    for i,(a,v,d,match)in enumerate(features):
        z=(a[:n]@v).view(n,size,2)
        if match is not None:z[:,(ACTIONS+EXTRA).index("Matched")]=match[:n]
        out[i]=z/d[:n,None]
    assert torch.isfinite(out).all()and (out>=0).all()
    return panel(out)


def slices(meta,start,stop):
    return [(x[start:stop],y,div[start:stop],None if mix is None else mix[start:stop])
            for x,y,div,mix in meta]


def extrema(view,options,z):
    # Mean of individually reselected winners across the two instrument
    # families. Within Foil, one method must cover all four cases. Single
    # requires one shared winner over Guided and Foil. Evaluate each loss
    # independently to avoid giving the new model a convenient comparator.
    for k,idx in options.items():
        if len(idx)==1:best=z[:,:,idx[0]]
        else:
            best=torch.full_like(z[:,:,0],torch.inf)
            for ids in idx.split(1024):
                best=torch.minimum(best,z.index_select(2,ids).amin(2))
        if k in ("Envelope","Paired"):
            yield ("Single"if k=="Envelope"else"PairedSingle"),best.clone()
        if len(idx)>1:best[0]=(best[1]+best[2])*.5
        yield k,best


def evaluate(raw,view,ctx,seeds,blocks,device):
    ns=names(view)
    index={k:i for i,k in enumerate(ns)}
    subsets=groups(view)
    ids={k:torch.tensor([index[x]for x in opt],device=device)for k,opt in subsets.items()}
    meta=[features(v,view,seeds,blocks[:,j],device)for j,v in enumerate(raw)]
    data={}
    point=None
    count=len(seeds)
    step=460 if view=="joint"else count
    for start in range(0,count,step):
        sl=slice(start,min(count,start+step))
        z=build(slices(meta,sl.start,sl.stop),view,sl.stop-sl.start,device)
        if point is None:
            assert z.shape[0]==len(PANEL)and z.shape[1]>=BASE
            point=z[:,:BASE].cpu().numpy().copy()
            for j,v in enumerate(raw):
                expected=matrix(v,view).sum(1)/v["target"][0].sum(0)
                at=PANEL.index(RECORDS[j])
                np.testing.assert_allclose(expected,point[at,1:],atol=2.e-11,rtol=1.e-8)
        for key,u in [("Ours",z[:,:,0]),*extrema(view,ids,z)]:
            if key not in data:data[key]=torch.empty((len(PANEL),count,2),device=device,dtype=z.dtype)
            data[key][:,sl]=u
        del z
    pred=data.pop("Ours").cpu().numpy()
    effects=[]
    perseed=[]
    for key,v in data.items():
        ref=v.cpu().numpy()
        assert (ref>0).all()
        gain=100.*(1.-pred[:,:,0]/ref[:,:,0])
        ratio=pred[:,:,1]/ref[:,:,1]
        a0,a1=np.quantile(gain[:,BASE:],[.025,.975],axis=1)
        b0,b1=np.quantile(ratio[:,BASE:],[.025,.975],axis=1)
        other={"Single":"Envelope","PairedSingle":"Paired"}.get(key,key)
        index0=ids[other].cpu().numpy()
        selected=point[:,0][:,index0]
        labels=np.asarray(ns,dtype=object)[index0[selected.argmin(1)]]
        if len(index0)>1 and key==other:labels[0]=[a+" | "+b for a,b in zip(labels[1],labels[2])]
        for j,p in enumerate(PANEL):
            item=dict(ctx,view=view,panel=p,method=ns[0],reference=key)
            effects.append(dict(item,winner=labels[j,0],winner_full=labels[j,1],center=pred[j,0,0],
                rival=ref[j,0,0],gain=gain[j,0],low=a0[j],high=a1[j],
                wins=int((gain[j,1:BASE]>0.).sum()),full=pred[j,0,1],other_full=ref[j,0,1],
                ratio=ratio[j,0],ratio_low=b0[j],ratio_high=b1[j]))
            if view in VIEWS and key in CLAIMS+("OldTrace","OldAKR","OldSelfScale","Uniform","WithinHole","Fixed"):
                perseed.extend(dict(item,slot=i,center=pred[j,i+1,0],other=ref[j,i+1,0],
                                    gain=gain[j,i+1],ratio=ratio[j,i+1])for i in SLOTS)
    ranking=[]
    for j,p in enumerate(PANEL):
        order=np.argsort(point[j,0,:,0],kind="stable")
        pos=0
        for i in order:
            if ns[i]=="Oracle":continue
            pos+=1
            if view=="joint"and pos>100 and i!=0:continue
            ranking.append(dict(ctx,view=view,panel=p,method=ns[i],rank=pos,
                            center=point[j,0,i,0],full=point[j,0,i,1],
                            sd=point[j,1:,i,0].std(ddof=1)))
    joint=None
    if view=="joint":
        joint=[dict(reader=k,strategy=a,**{p:point[j,0,i,0]for j,p in enumerate(PANEL)})
               for i,(k,a)in enumerate(product(READERS,ACTIONS))]
    return dict(effects=effects,seeds=perseed,ranks=ranking,joint=joint)


def run(home,i,keys,device="cuda"):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    t,g,rate=JOBS[i]
    book=records(home,keys)
    raw=[bundle(home,t,book[p,rate,g])for p in RECORDS]
    ctx=dict(clock=t,gap=g,rate=rate)
    seeds,blocks=draws()
    folder=home/ROOT/str(i)
    files={}
    for view in METHODS:
        outcome=evaluate(raw,view,ctx,seeds,blocks,device)
        for title,rows in outcome.items():
            if not rows:continue
            f=folder/(view+"_"+title+".csv")
            table(f,rows)
            files[f.name]=ar.stamp(f)
        print("complete",i,g,t,rate,view,len(outcome["effects"]),flush=True)
    ar.put(folder/"proof.json",dict(slot=i,context=ctx,keys=keys,files=files,seed=SEED,draws=DRAWS))
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,path,*keys=sys.argv[1:]
    run(Path(path),int(i),keys)
