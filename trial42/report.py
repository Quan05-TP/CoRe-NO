"""Reconstruct auditable CSVs from scored tables without retraining."""
from collections import defaultdict
from pathlib import Path
from threadpoolctl import threadpool_limits
import csv,io,json
import numpy as np
from . import comparison as D,evaluate as Q,receipt as R,experiment as A,resample as B
from span41 import measure as M


def csv_bytes(rows):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(float(v),".13g")if isinstance(v,(np.floating,float,np.ndarray))else v
                    for k,v in row.items()})
    return f.getvalue().encode()


def exact(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():assert path.read_bytes()==data,path
    else:path.write_bytes(data)


def results(dest,rows):
    pins={}
    for k,v in rows.items():
        s=csv_bytes(v)
        exact(dest/(k+".csv"),s)
        pins[k]=dict(length=len(v),digest=R.sha(s))
    return pins


def calibration(data):
    names=Q.schema()["cal"]
    rows=[]
    for (key,b,i),v in zip(names,data):
        for panel,z in zip(A.PANELS,v):
            for status,q in zip(("all","active"),z):
                m=dict(zip(M.CAL,q))
                rows.append(dict(clock=b,method=key,seed=A.SEEDS[i]if b!="static"else "",
                    panel=panel,which=status,**m,
                    skill=B.gain(m["error"],m["hold"]),
                    retainedSkill=B.gain(m["retainedError"],m["retainedHold"])))
    return rows


def decomposition(blocks):
    rows={"calibration":calibration(blocks["cal"])}
    lookup=Q.schema()
    for name in ("basis","freq","perturb"):
        sums=defaultdict(list)
        for (k,b,_),val in zip(lookup[name],blocks[name]):sums[k,b].append(val)
        for (k,b),values in sums.items():
            assert len(values)==(1 if b=="static"else 8)
            for panel,v in zip(A.PANELS,np.mean(values,axis=0)):
                meta=dict(clock=b,method=k,panel=panel)
                if name=="freq":
                    for j,a in enumerate(v):
                        D.add(rows,"depth",dict(**meta,depth=j+1,**M.frequency(a)))
                        D.add(rows,"support",dict(**meta,depth=j+1,**dict(zip(M.FREQUENCY,a))))
                elif name=="basis":
                    for scale,a in zip(M.BANDS,v):
                        z=dict(zip(M.DETAIL,a))
                        D.add(rows,"projection",dict(**meta,scale=scale,**z,
                                  skill=B.gain(z["error"],z["base"]),
                                  signedLimit=B.gain(z["oracle"],z["base"]),
                                  positiveLimit=B.gain(z["positiveOracle"],z["base"]),
                                  meanCos=M.ratio(z["direction"],z["support"])))
                else:
                    for style,value in zip(Q.SHIFTS,v):
                        D.add(rows,"perturb",dict(**meta,variant=style,disagreement=value))
    for (k,b,i),v in zip(lookup["rule"],blocks["rule"]):
        for panel,arr in zip(A.PANELS,v):
            for tag,z in zip(M.REGIONS,arr):
                a=dict(zip(M.GATE,z))
                count=a.pop("n")
                D.add(rows,"rule",dict(clock=b,method=k+".Supported",panel=panel,
                    seed=A.SEEDS[i]if b!="static"else "",group=tag,n=count,
                    skill=B.gain(a["error"],a["hold"]),**{j:M.ratio(v,count)for j,v in a.items()}))
    for panel,arr in zip(A.PANELS,blocks["source"][0]):
        for method,cell in zip(M.FAMILIES,arr):
            for tag,z in zip(M.SUBSETS,cell):
                a=dict(zip(M.SOURCE_DIAG,z))
                count=a.pop("n")
                D.add(rows,"external",dict(method=method,panel=panel,subset=tag,n=count,
                       skill=B.gain(a["raw"],a["hold"]),first=B.gain(a["alternative"],a["hold"]),
                       comparison=B.gain(a["reversed"],a["hold"]),
                       externalGain=B.gain(a["prefixError"],a["prefixBase"]),
                       **{j:M.ratio(v,count)for j,v in a.items()}))
    return rows


def cost(doc):
    a=doc["gpu"]
    rows={}
    for slot,(n,z)in enumerate(zip(a["nodes"],a["done"])):
        D.add(rows,"stages",dict(slot=slot,seed=A.SEEDS[slot],
             prepare=n["generate"],dataLoad=n["load"],prediction=z["elapsed"],
             outputPeakBytes=z["peak"],memoryAndLaw=z["cost"]["libraries"],
             sourceContext=z["cost"]["source"],caseContext=z["cost"]["cases"],
             witness=z["cost"]["witness"],projection=z["cost"]["projection"],
             alternative=z["cost"]["alternative"],profile=z["cost"]["profile"],data=n["bank"],partition=z["partition"]))
    for k in A.MODELS:
        for i,seed in enumerate(A.SEEDS):
            w=a["fits"][k+"_"+str(i)]
            h=w["clock"]
            for b in A.CLOCKS:
                t,s=h["used"][b]
                D.add(rows,"training",dict(clock=b,model=k,seed=seed,
                      parameters=h["parameters"],steps=t,seconds=s,
                      setup=h["setup"],init=h["init"],peakBytes=w["peak"],
                      sharedFitSeconds=w["seconds"],sharedTotalSeconds=w["total"],
                      draw=h["draw"],terminalLoss=h["final_loss"]))
    names=sorted(set(k for rec in a["out"].values()for k in rec["seconds"]))
    for (slot,k,b),s in R.keys():
        z=a["out"][s]["seconds"]
        D.add(rows,"inference",dict(clock=b,model=k,slot=slot,**{h:z.get(h,"")for h in names}))
    for k,z in doc["cpu"].items():
        D.add(rows,"local",dict(model=k,seconds=z["seconds"],pretrained=z["pretrained"]))
    return rows


def audit(rows,blocks,layout,check_local=None):
    # Independent raw vs normalized and seed vs point identities.
    paired={(r["clock"],r["panel"],r["method"]):r for r in rows["paired"]}
    env={(r["clock"],r["panel"],r["primary"],r["pool"],r["rule"]):r for r in rows["envelopes"]}
    assert len(paired)==2*(len(A.PANELS)+len(A.COMPOUNDS))*len(A.METHODS)
    assert len(rows["decision"])==2*len(D.POOLS)*len(D.CORE) and len(rows["strata"])==2*len(layout.extra)*len(A.METHODS)
    assert len(env)==2*(len(A.PANELS)+2*len(A.COMPOUNDS))*(len(A.POOLS)+1) and len(rows["seed_risk"])==len(paired)
    def eq(a,b):
        if not np.isclose(a,b,rtol=1.e-9,atol=2.e-13,equal_nan=True):raise ValueError((a,b))
    for b in A.CLOCKS:
        for k in A.PANELS:
            hold=paired[b,k,"Hold"]["rmse"]
            eq(hold,blocks["static"][A.STATIC.index("Hold"),layout.segments[k]].mean())
            for j in A.METHODS:
                a=paired[b,k,j]
                eq(a["hold"],hold)
                eq(a["risk"],M.ratio(a["rmse"],hold))
                eq(a["gain"],B.gain(paired[b,k,A.NOMINEE]["risk"],a["risk"]))
        for k,w in A.COMPOUNDS.items():
            for j in A.METHODS:
                eq(paired[b,k,j]["risk"],sum(paired[b,t,j]["risk"]*v for t,v in w.items()))
            for pool,members in A.POOLS.items():
                refs=np.array([[paired[b,t,j]["risk"]for j in members]for t in w])
                per=env[b,k,A.NOMINEE,pool,"perPanel"]["ref"]
                common=env[b,k,A.NOMINEE,pool,"common"]["ref"]
                weight=np.array(list(w.values()))
                eq(np.min(weight@refs),common)
                eq(weight@refs.min(axis=1),per)
                if np.isfinite(per):assert per<=common+1.e-12*max(1.,common)
    for z in rows["seed_risk"]:
        vals=[z[str(s)]for s in A.SEEDS]
        eq(np.mean(vals),paired[z["clock"],z["panel"],z["method"]]["risk"])
    for row in rows["perturb"]:
        b,k,m=row["clock"],row["panel"],row["method"]
        if b=="static":b=A.CLOCKS[0]
        x=paired[b,k,m+".Native"]["rmse"]
        y=paired[b,k,m+"."+row["variant"]]["rmse"]
        assert abs(x-y)<=row["disagreement"]+1.e-11*max(x,y,1.e-15)
    for r in rows["calibration"]:
        if r["n"]==0:continue
        assert 0.<=r["win"]<=r["active"]<=1.
        assert -.00001<=r["prob"]<=1.00001 and -.00001<=r["brier"]<=1.00001
        if r["which"]!="all":continue
        k=r["method"].replace(".Fit",".Full")
        b=A.CLOCKS[0]if r["clock"]=="static"else r["clock"]
        if k in A.STATIC:raw=blocks["static"][A.STATIC.index(k)]
        else:raw=blocks["trained"][A.CLOCKS.index(b),A.SEEDS.index(r["seed"]),A.TRAINED.index(k)]
        eq(r["error"],raw[layout.segments[r["panel"]]].mean())
    for r in rows["external"]:
        if r["subset"]!="all":continue
        k=r["method"]
        p=r["panel"]
        eq(r["raw"],paired[A.CLOCKS[0],p,"Free."+k]["rmse"])
        eq(r["hold"],paired[A.CLOCKS[0],p,"Hold"]["rmse"])
    bins=defaultdict(list)
    for r in rows["rule"]:
        bins[r["method"],r["panel"],r["clock"],r["seed"]].append(r)
    for r in rows["calibration"]:
        if r["which"]!="all"or not r["method"].endswith(".Supported"):continue
        cells=bins[r["method"],r["panel"],r["clock"],r["seed"]]
        assert len(cells)==len(M.REGIONS)
        eq(r["n"],sum(c["n"]for c in cells))
        for k in ("error","hold","win","active"):
            eq(r[k],sum(c["n"]*c[k]for c in cells if c["n"]>0)/r["n"])
    if check_local is not None:
        y,cpu=check_local
        for k in A.LOCAL:
            err=cpu[k][layout.order]-y[:,R.CORE]
            alt=np.linalg.norm(err,axis=1)/4.
            v=layout.group(alt)
            np.testing.assert_allclose(v,blocks["static"][A.STATIC.index(k)],rtol=5.e-13,atol=1.e-30)
    return True


def run(commit,expected,packet,packet_sha,archive,digest,script,output):
    with threadpool_limits(1):
        layout,y,doc,cpu,signature=Q.unpack(packet,packet_sha,expected)
        assert R.read(commit/"all_predictions42.json")==doc
        assert R.read(commit/"archive.json")["pin"]==expected
        header,blocks=Q.fetch(archive,digest,layout)
        for k,v in dict(script=script,commitment=expected,request=packet_sha,target=signature,
                        forecasts=16*len(A.TRAINED)+len(A.STATIC),code=Q.CODE,mask=Q.MASK,files=16*len(A.MODELS)+4).items():
            assert header[k]==v,k
        rows,flags=D.build(blocks,layout)
        rows.update(decomposition(blocks))
        rows.update(cost(doc))
        assert audit(rows,blocks,layout,(y,cpu))
        pins=results(output/"report",rows)
        receipt=dict(digest=digest,file=archive.name,header=header,pins=pins,flags=flags)
        exact(output/"return.json",R.encode(receipt)+b"\n")
        print("checked",R.pin(receipt),len(rows),flags)
    return rows,flags
