"""H270. Paired intervals with reselection under the H268 commitment.

Draw across records, preserving the recording index in the first
release across strides, ICs, operators and methods. Pair training
indices across the eight fitted replicates. Never select on test
records except in the explicitly retrospective comparator envelope.
"""
from pathlib import Path
import torch,numpy as np,sys,math
from . import score269 as s,report150 as rep
from .registry import ar,save,table,SLOTS
from .report69 import archive
STAGE="boot270a"
KEY="9df20099461b1b2127c2b19902e2b7df6626ed154524d6d332e7f838a1b7f040"
SEED=27039493
R=10000
STEP=200
EXPERIMENTS=[(metric,clk,name)for metric in ("shape","full")for clk in s.CLOCKS for name in s.SYSTEMS]


def load(home):
    doc=s.m.load(home/s.STAGE,KEY)
    assert doc["locks"]==s.PROOFS and doc["primary"]==s.PRIMARY
    return doc


def replace(n,offset):
    gen=np.random.default_rng(SEED+offset)
    x=gen.multinomial(n,np.full(n,1./n),size=R)
    return s.old.gpu(np.concatenate((np.ones((1,n),dtype=np.int64),x),0))


def group(sums,base,sample,seeds):
    # sums is [seeds, rows, methods]. The first entry is the point estimator.
    a=sums.transpose(0,1).reshape(len(base),-1)
    original=sums.sum(1)/base.sum()if base.sum()>0.else torch.full_like(sums[:,0],torch.nan)
    output=[]
    for i,w in enumerate(sample.split(STEP)):
        sub=seeds[i*STEP:i*STEP+len(w)]
        mass=w@base
        numer=(w@a).reshape(len(w),8,-1)
        ans=torch.bmm(sub[:,None],numer).squeeze(1)/torch.where(mass>0,mass,torch.nan)[:,None]
        if i==0 and mass[0]>0:
            torch.testing.assert_close(ans[0],original.mean(0),atol=1.e-12,rtol=1.e-11)
        if i==2 and mass[0]>0:
            direct=(sums*w[0][None,:,None]*sub[0,:,None,None]).sum((0,1))/mass[0]
            torch.testing.assert_close(ans[0],direct,atol=1.e-12,rtol=1.e-11)
        output.append(ans)
    return torch.cat(output),original


def reduce(values):
    if len(values)==1:return values[0]
    return tuple(torch.stack(v).nanmean(0)for v in zip(*values))


def draw(home,doc,metric,clk,name):
    ids=[k for k in s.d.PARTS if k==name or k[:-1]==name]
    weights=replace(8,1)/8.
    samples=replace(50,2) if name not in s.d.data.SOURCE else replace(s.d.data.counts(name),3+s.d.data.SOURCE.index(name))
    groups=[]
    idx=s.METRICS.index(metric)
    bad=[]
    for k in ids:
        num,base,_=s.read(home/s.STAGE,k,clk,doc)
        u=s.old.gpu(num[:,idx])
        v=s.old.gpu(base[idx])
        pieces=[]
        for ic,sl in list(s.slices(k))[int(len(ids)>1):]:
            a,b=group(u[:,sl],v[sl],samples,weights)
            bad.append(dict(system=name,metric=metric,clock=clk,panel=k,ic=ic,
                      defined=int(a[0,0].isfinite()),missing=int(a[1:,0].isnan().sum())))
            pieces.append((a,b))
        groups.append(reduce(pieces))
    a,b=reduce(groups)
    assert a.isfinite().all()and b.isfinite().all(),name
    torch.testing.assert_close(a[0],b.mean(0),atol=1.e-11,rtol=1.e-11)
    return a,b,bad


def file(root,j):return root/f"block{j}.npz"


@torch.no_grad()
def run(root,home,i):
    s.d.b.timecheck()
    doc=load(home)
    for j in range(i,len(EXPERIMENTS),8):
        fn=file(root,j)
        tag=fn.with_suffix(".json")
        if tag.exists():
            assert ar.stamp(fn)==ar.get(tag)["sha"]
            continue
        key=EXPERIMENTS[j]
        a,b,bad=draw(home,doc,*key)
        h=save(fn,values=a.cpu().numpy(),seed=b.cpu().numpy())
        ar.put(tag,dict(source=KEY,sha=h,experiment=key,missing=bad))
        print("done",i,j,*key,float(a[0,doc["names"].index(s.PRIMARY)]),flush=True)
    print("end",i,flush=True)

def envelope(arr,idx):
    # Keep only order statistics and their point labels. Numeric blocks
    # remain on the cluster, including all seed estimates.
    v=arr[:,idx]
    return v.min(1),idx[v[0].argmin()]


def intervals(b,ours):
    dx=b-ours
    assert np.isfinite(dx).all()
    out=dict(ours=ours[0],other=b[0],gain=dx[0],positive=np.mean(dx[1:]>0))
    for count,name in ((1,""),(4,"_four"),(18,"_eighteen")):
        a=.025/count
        lo,hi=np.quantile(dx[1:],[a,1.-a])
        out["low"+name]=lo
        out["high"+name]=hi
    return out


def seal(root,home):
    doc=load(home)
    names=doc["names"]
    g=s.indices(names)
    pos=names.index(s.PRIMARY)
    missed=[]
    checks=[]
    cmp=[]
    results=[]
    files={}
    # Cross-check independently evaluated H269 points.
    ref=rep.read(home/s.STAGE/"systems.csv")
    check={(r["system"],r["clock"],r["metric"]):float(r["error"]) for r in ref}
    compare=(*s.p.NAMES,"legacy_Legacy_Trace","legacy_Lens_H53","legacy_Legacy_AKR",
        "policy_Recover233","raw_phase_Weak","raw_phase_Flight","symbol_Symbol","symbol_Natural")
    for metric in ("shape","full"):
        for clk in s.CLOCKS:
            avg=None
            separate={q:[]for q in g}
            seeds=None
            for k in s.POOLS:
                if k=="Equal8":
                    x=avg
                    init=seeds
                else:
                    key=(metric,clk,k)
                    j=EXPERIMENTS.index(key)
                    path=file(root,j)
                    tag=path.with_suffix(".json")
                    meta=ar.get(tag)
                    assert meta["source"]==KEY and tuple(meta["experiment"])==key
                    files[path.name]=dict(sha=meta["sha"],metadata=ar.stamp(tag))
                    missed+=meta["missing"]
                    work=ar.load(path,meta["sha"])
                    x=work["values"]
                    init=work["seed"]
                    if k in s.d.data.TOP:
                        avg=(avg if avg is not None else 0.)+x/8.
                        seeds=(seeds if seeds is not None else 0.)+init/8.
                assert np.isclose(x[0,pos],check[k,clk,metric],rtol=1.e-10,atol=1.e-12)
                def emit(pool,tag,y,versus):
                    cmp.append(dict(panel=k,clock=clk,metric=metric,pool=pool,rival=tag,
                                 seed_wins=(int(np.sum(init[:,pos]<versus))if versus is not None else ""),
                                 **intervals(y,x[:,pos])))
                for pool,ids in g.items():
                    y,t=envelope(x,ids)
                    emit(pool,names[t],y,init[:,t])
                    if k in s.d.data.TOP:separate[pool].append(y)
                    if k=="Equal8":
                        assert len(separate[pool])==8
                        emit(pool+"_separate","per_equation",np.mean(separate[pool],0),None)
                for other in compare:
                    if other in names and other!=s.PRIMARY:
                        j=names.index(other)
                        emit("single",other,x[:,j],init[:,j])
                for i in range(8):
                    row=init[i]
                    b={key:min(row[idx])for key,idx in g.items()}
                    results.append(dict(panel=k,metric=metric,clock=clk,slot=i,ours=row[pos],**b))
                if metric=="shape"and k=="Equal8":
                    for r in cmp:
                        if r["clock"]==clk and r["metric"]==metric and r["panel"]==k and r["pool"] in ("eligible","matched","earlier","eligible_separate"):
                            print(clk,r["pool"],r["rival"],*[round(r[z],6)for z in ("ours","other","low_four","high_four")])
            for pool in g:
                key=[r for r in cmp if r["metric"]==metric and r["clock"]==clk and r["pool"]==pool and r["panel"]in s.SYSTEMS[:-1]]
                assert len(key)==9
                checks.append(dict(metric=metric,clock=clk,pool=pool,
                    better=sum(int(r["gain"]>0)for r in key),significant=sum(int(r["low_eighteen"]>0)for r in key),
                    behind=sum(int(r["high_eighteen"]<0)for r in key),total=len(key)))
    output=[]
    for name,rows in (("compare",cmp),("seed",results),("cells",missed),("count",checks)):
        output.append(name+".csv")
        table(root/output[-1],rows)
    ar.put(root/"sealed.json",dict(source=KEY,files=files,seed=SEED,repeats=R,
                          reports={k:ar.stamp(root/k)for k in output}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json",*output],"pack270_")


if __name__=="__main__":
    folder,home,i=sys.argv[1:]
    assert folder==STAGE
    if i=="summary":seal(Path(folder),Path(home))
    else:run(Path(folder),Path(home),int(i))
