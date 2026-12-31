"""Paired study and training-slot resampling under the H132 protocol."""
from pathlib import Path
import sys,time,numpy as np
from . import reduce133 as r,estimate108 as b
from .registry import table,ar

P=r.PANELS
ACCOUNT="interval133a"
DRAWS=10000
ALPHA=.05
SEED=1321213
SIZE=250
MAIN=r.MAIN
CONFIGS=(("cluster",14,"time","center"),("run",14,"time","center"),
    ("alt",14,"time","center"),("initial",14,"time","center"),
    ("cluster",14,"fixed","center"),("cluster",14,"early","center"),
    ("cluster",14,"time","full"),("cluster",4,"time","center"),
    ("cluster",4,"fixed","center"),("cluster",4,"early","center"),("cluster",4,"time","full"),
    ("cluster",14,"time","constant"),("cluster",4,"time","constant"),
    ("initial",4,"time","center"),("alt",4,"time","center"),("run",4,"time","center"))


def data(home,key,g):
    return [r.legacy.item(home/r.ROOT,p+str(g),key)for p in P]


def summarize(z,labels,pools):
    target=z[:,labels.index(MAIN)]
    ans=dict(primary=target)
    for name,ids in pools.items():
        score=z[:,ids].min(1)
        ans[name+"_best"]=score
        ans[name+"_margin"]=score-target
    for k in (*r.MECHANISM,*r.SELECT):
        ans[k]=z[:,labels.index(k)]-target
    return ans


def resample(values,labels,config,draws=DRAWS):
    unit,g,clock,mode=config
    j=r.CLOCKS.index(clock)
    loss=r.LOSS.index(mode)
    pools=r.pools(labels)
    rng=np.random.default_rng(SEED+r.GROUPS.index(unit))
    slots=b.counts(rng,draws,r.K)
    sources=[]
    sizes=[]
    for d in values:
        x,y=b.collapse(d["num"][:,:,j,loss,:],d["den"][:,loss],d[unit])
        sources.append((x,y,b.counts(rng,draws,len(y))))
        sizes.append(len(y))
    assert len(sources)==len(P)
    full={"Five":np.full(len(P),1./len(P))}
    if config==CONFIGS[0]:
        for i,p in enumerate(P):
            w=(np.arange(len(P))!=i).astype(float)
            full["Omit"+p]=w/w.sum()
    stats={}
    def add(study,d):
        for k,u in d.items():stats.setdefault((study,k),[]).append(u)
    for start in range(0,draws+1,SIZE):
        sl=slice(start,start+SIZE)
        z=[b.sample(x,y,u[sl],slots[sl])for x,y,u in sources]
        groups=[summarize(x,labels,pools)for x in z]
        for name,v in zip(P,groups):add(name,v)
        for study,weight in full.items():
            joint=summarize(b.weighted(z,weight),labels,pools)
            for name in pools:
                best=b.weighted([u[name+"_best"]for u in groups],weight)
                joint[name+"_systems"]=best
                joint[name+"_systems_margin"]=best-joint["primary"]
            add(study,joint)
    rows=[]
    for (study,qty),seq in stats.items():
        a=np.concatenate(seq)
        assert len(a)==draws+1
        basic=b.bounds(a,ALPHA)
        wide=b.bounds(a,ALPHA/len(P))
        multi=b.bounds(a,ALPHA/len(r.MECHANISM))
        rows.append(dict(grouping=unit,gap=g,clock=clock,loss=mode,panel=study,
             clusters=sizes[P.index(study)]if study in P else "",quantity=qty,**basic,
             simultaneous_lo=wide["lo"] if study in P else "",
             simultaneous_hi=wide["hi"] if study in P else "",
             mechanism_lo=multi["lo"] if study=="Five"and qty in r.MECHANISM else "",
             mechanism_hi=multi["hi"] if study=="Five"and qty in r.MECHANISM else ""))
    return rows


def classify(rows):
    index={(v["grouping"],int(v["gap"]),v["clock"],v["loss"],v["panel"],v["quantity"]):v
           for v in rows}
    assert len(index)==len(rows)
    def get(p,q,config=CONFIGS[0]):return index[(*config,p,q)]
    def positive(v,key):return int(v["missing"])==0 and float(v[key])>0.
    def test(p,q,key="lo",config=CONFIGS[0]):return positive(get(p,q,config),key)
    def goodness(p):
        z=get(p,"main_margin")
        return int(z["clusters"])>=10 and positive(z,"simultaneous_lo")
    studies={p:goodness(p)for p in P}
    g=sum(studies.values())
    pools=("main_systems_margin","matched_systems_margin")
    primary=all(test("Five",q)for q in pools)
    fixed=all(test("Five",q,"point",CONFIGS[4])for q in pools)
    branch={q:test("Five",q,"mechanism_lo") for q in r.MECHANISM}
    value=all(branch[q]for q in r.MECHANISM[:3])
    direction=all(branch[q]for q in r.MECHANISM[3:])
    full=all(test("Five",q,"point",CONFIGS[6])for q in pools)
    strong=primary and fixed and g>=3 and value
    return dict(envelopes=primary,fixed=fixed,studies=studies,wins=g,
                comparisons=branch,usable=value,chronology=direction,full_positive=full,
                multisystem=strong,with_chronology=strong and direction)


def run(root,home,key,i,total):
    doc=r.verified(home,key)
    assert root.name==ACCOUNT
    start=time.monotonic()
    for j,config in enumerate(CONFIGS):
        if j%total!=i:continue
        f=root/f"interval{j}.csv"
        if f.with_suffix(".json").exists():
            note=ar.get(f.with_suffix(".json"))
            assert note["seal"]==key and note["sha"]==ar.stamp(f)
            continue
        values=data(home,key,config[1])
        rows=resample(values,doc["readers"],config)
        table(f,rows)
        ar.put(f.with_suffix(".json"),dict(config=config,seal=key,sha=ar.stamp(f)))
        print("checked",j,len(rows),round(time.monotonic()-start,2),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    job,path,key,i,n=sys.argv[1:]
    run(Path(job),Path(path),key,int(i),int(n))
