"""Audit all three releases, and reduce the paired H45 ablations locally."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from . import paired as J,protocol as P,reduce as E
from design43 import records as R
K=J.K


def previous(work,directory,g):
    s=E.SETS[g]
    prev=R.read(Path(J.ORIGIN[g])/"return.json")
    h=prev["header"]
    q=h["commitment"]
    file=work/"h19"/("Targets"+g[1:]+q[:10]+".zip")
    doc,m,y,cpu,sig=s.C.unpack(file,h["request"],q)
    assert not cpu["Hold"].any() and sig==h["target"]
    index=s.Index(m)
    h0,old=s.fetch(directory/"receipts"/prev["file"],prev["digest"],index)
    assert h0==h
    return index,old,doc["gpu"],dict(index=index.meta,target=sig,request=[q,h["request"]],
        schema=R.pin(E.schema(g)))


def check(h,history):
    assert h["protocol"]==R.pin(P.manifest())
    for g,(_,_,doc,archive)in history.items():
        assert h["archives"][g]==archive and doc["source"]==h["source"]
        assert doc["readings"]==h["readings"][g]
        assert [a["gpu"][0]for a in h["gpu"]]==[a["gpu"][0]for a in doc["gpu"]]
    assert len({a["gpu"][0]for a in h["gpu"]})==8
    for i,seed in enumerate(P.SEEDS):
        ref=history["h43"][2]["fits"]["Conv_"+str(i)]["clock"]["draw"]
        for k in P.FIT:
            a=h["fits"][k+"_"+str(i)]
            s=a["clock"]
            assert s["draw"]==ref and s["seed"]==seed
            assert all(s[b]==v for b,v in P.BUDGET.items())
            assert a["code"]==h["code"]and a["source"]==h["source"]
            assert a["model"]==k and a["slot"]==i
            assert s["used"]["time"][1]<=P.BUDGET["limit"]
            assert s["used"]["fixed"][0]==P.BUDGET["fixed"]
            for g in E.SETS:
                for c in P.CLOCKS:
                    v=h["files"][g+"_"+R.identifier(i,k,c)]
                    assert v["weights"]==a["weights"]and set(v["times"])==set(P.columns(k))
                    assert v["readings"]==h["readings"][g] and v["source"]==h["source"]
                    assert min(v["times"].values())>0
        for g in E.SETS:
            key=P.STATIC[i]
            v=h["files"][g+"_"+R.identifier(i,key,"static")]
            assert 0<v["control"]["fit"]<=P.BUDGET["limit"] and v["times"]>0
            assert v["readings"]==h["readings"][g] and v["source"]==h["source"]


def details(g,obj):
    data=obj.new
    s=E.SETS[g]
    for b,clock in enumerate(P.CLOCKS):
        choices=data["decision"][b].mean(0)
        for j,panel in enumerate(s.A.PANELS):
            meta=dict(clock=clock,panel=panel)
            n=s.A.SIZES[j]
            lo,hi=obj.index.starts[j:j+2]
            cost=obj.data["cluster"][b,:,:,lo:hi].sum(2).mean(0)
            zero=cost[obj.zero]
            for i,method in enumerate(E.names(g)):
                v=data["direction"][b,:,i,j].mean(0)
                scale,plus,oracle,harm,negative,dot,pp,yy=v
                value=cost[obj.pos[method]]
                assert oracle<=min(value,zero)+1.e-7*(1.+zero)
                assert negative<=harm+1.e-9
                obj.emit("directions",dict(**meta,method=method,risk=K.divide(value,zero),
                    amplitude=K.divide(scale,zero),aligned=plus/n,oracle=K.divide(oracle,zero),
                    positiveExcess=K.divide(harm,zero),opposedShare=K.divide(negative,harm),
                    cosine=K.divide(dot,np.sqrt(pp*yy)),oracleMSEMultiplier=K.divide(dot,pp)))
            for i,k in enumerate(P.FIT):
                v=data["cal"][b,:,i,j]
                np.testing.assert_allclose(v[:,6]*n,zero,rtol=1.e-10,atol=1.e-14)
                a=dict(**meta,model=k)
                obj.emit("calibration",dict(**a,**dict(zip(E.METER,v.mean(0))),
                         probability=v[:,1].mean()/n))
                if k not in P.FEATURED:continue
                obj.emit("policy",dict(**a,n=n,**dict(zip(E.POLICY,choices[i,j]))))
                for q,name,keys in (("kept","coverage",s.QUOTAS),("bins","bin",range(s.BINS))):
                    for l,cut in enumerate(keys):
                        m=data[q][b,:,i,j,l].mean(0)
                        obj.emit(q,dict(**a,**{name:cut},**dict(zip(s.CUT,m)),skill=K.gain(m[1],m[2])))


def costs(h):
    rows=[]
    for i,seed in enumerate(P.SEEDS):
        for g in E.SETS:
            for k in P.FIT:
                a=h["fits"][k+"_"+str(i)]
                v=a["clock"]
                for c in P.CLOCKS:
                    meta=h["files"][g+"_"+R.identifier(i,k,c)]
                    for name,elapsed in meta["times"].items():
                        rows.append(dict(archive=g,method=k+"."+name,clock=c,slot=i,seed=seed,
                            steps=v["used"][c][0],trainSeconds=v["used"][c][1],
                            inferSeconds=elapsed,peak=a["peak"]))
            key=P.STATIC[i]
            v=h["files"][g+"_"+R.identifier(i,key,"static")]
            rows.append(dict(archive=g,method=key,clock="static",slot=i,seed="",steps="",
                    trainSeconds=v["control"]["fit"],inferSeconds=v["times"],peak=""))
    return rows


def run(work,originals,path,sha,repo):
    hist={g:previous(work,originals[g],g)for g in E.SETS}
    h,d=E.fetch(path,sha,{g:v[0]for g,v in hist.items()})
    check(h,hist)
    out=defaultdict(list)
    out["costs"]=costs(h)
    fields="source statistic count zeros unseen above2 above8 above100 q50 q99 q999 maximum".split()
    for row in h["influence"]:
        assert len(row)==len(fields)
        out["influence"].append(dict(zip(fields,row)))
    with J.threadpool_limits(2):
        for g,(index,old,_,_)in hist.items():
            obj=J.Compare(g,index,old,d[g])
            details(g,obj)
            for k,v in obj.calculate().items():out[k].extend(v)
            print("verified",g,len(obj.labels),flush=True)
    folder=repo/"report"
    folder.mkdir(exist_ok=True,parents=True)
    pins={}
    for k,v in out.items():
        f=folder/(k+".csv")
        R.put(f,J.T.serialize(v))
        pins[k]=R.checksum(f)
    R.put(repo/"return.json",R.encode(dict(header=h,pins=pins,digest=sha,file=path.name)))
    return out
