"""Local report from authenticated post-commit sufficient statistics."""
from collections import defaultdict
from pathlib import Path
import csv,io
import numpy as np
from . import scoring as S,bootstrap as B,records as R,protocol as A,custody as C


def diagnostics(blocks,put):
    for b,clock in enumerate(A.CLOCKS):
        for i,seed in enumerate(A.SEEDS):
            for j,k in enumerate(A.FEATURED):
                for l,panel in enumerate(A.PANELS):
                    ix=(b,i,j,l)
                    info=dict(clock=clock,seed=seed,model=k,panel=panel)
                    m=dict(zip(S.METER,blocks["calibration"][ix]))
                    policy=dict(zip(S.POLICY,blocks["policy"][ix]))
                    bins=blocks["bins"][ix]
                    ece=np.abs(bins[:,3]-bins[:,4]).sum()/m["n"]
                    q=dict(**m,winRate=m["wins"]/m["n"],skill=B.gain(m["error"],m["hold"]),
                           ece=ece,calGap=m["prediction"]-m["wins"]/m["n"])
                    if m["auc"]<0:q["auc"]=np.nan
                    put("calibration",dict(**info,**q))
                    move=policy["openChange"]
                    shift=B.divide(m["error"]-policy["openCost"],m["hold"])
                    put("sensing",dict(**info,**policy,windows=int(m["n"]),error=m["error"],
                        hold=m["hold"],regretNorm=B.divide(policy["regret"],m["hold"]),
                        upperSkill=B.gain(policy["best"],m["hold"]),
                        openGain=B.gain(m["error"],policy["openCost"]),
                        staticGain=B.gain(m["error"],policy["staticCost"]),
                        switchRate=move/m["n"],deltaNormalized=shift))
                    def segment(z):
                        n,e,h,w,g=z
                        return dict(n=int(n),error=B.divide(e,n),hold=B.divide(h,n),win=B.divide(w,n),
                                    confidence=B.divide(g,n),skill=B.gain(e,h))
                    for bb,z in enumerate(bins):
                        put("bins",dict(**info,bin=bb,**segment(z)))
                    for rate,z in zip(S.QUOTAS,blocks["retained"][ix]):
                        put("retained",dict(**info,keep=rate,**segment(z)))


def timings(doc,put):
    g=doc["gpu"]
    for i,seed in enumerate(A.SEEDS):
        dev=g["gpu"][i]
        for k in A.roster(i):
            a=g["fits"][f"{k}_{i}"]
            w=a["clock"]
            for c in A.CLOCKS:
                n,t=w["used"][c]
                put("training",dict(model=k,seed=seed,slot=i,clock=c,parameters=w["parameters"],
                    steps=n,seconds=t,batch=w["batch"],lr=w["lr"],peakBytes=a["peak"],
                    setup=w["setup"],init=w["init"],elapsed=a["seconds"],total=a["total"],
                    orderError=dict((q[0],q[2])for q in a["checks"])[c],
                    draw=w["draw"],gpu=dev["gpu"][0]))
    for i,k,c in list(R.inventory())+[(-1,k,"static")for k in A.STATIC[:3]]:
        local=k in A.STATIC[:3]
        row=doc["cpu"][k]if local else g["files"][R.identifier(i,k,c)]
        for label,t in row["times"].items():
            name=k+"."+label if i>=0 else k
            put("inference",dict(method=name,seed=A.SEEDS[i]if i>=0 else "",clock=c,
                  stage="fit"if label=="fit"else "forecast",hardware="CPU"if local else "GPU",seconds=t))


def flags(rows,put):
    out=defaultdict(list)
    for a in rows["envelopes"]:
        if a["rule"]=="common":continue
        out[a["panel"],a["pool"]].append(a)
    success=set()
    for (p,k),a in out.items():
        assert tuple(w["clock"]for w in a)==A.CLOCKS
        repeated=bool(a[0]["replicated"])
        passed=all(w["pass95"] for w in a)
        if repeated and passed:success.add((p,k))
        put("decision",dict(panel=p,pool=k,replicated=int(repeated),
            gainFixed=a[0]["gain"],gainTime=a[1]["gain"],
            both=int(passed),stable=int(passed and repeated)))
    required=A.PANELS+("Porous","Combined")
    ok={k:all((p,k)in success for p in required)for k in B.LEADERS}
    ok["broad"]=ok["practical"]
    ok["decoderAndBroad"]=ok["practical"]and ok["same"]
    ok["thermal"]=("Porous","practical")in success
    ok["thermalDecoder"]=ok["thermal"]and ("Porous","same")in success
    return ok


def checks(rows,blocks,index,y=None,cpu=None):
    # Independent raw calculations use panel counts instead of the
    # per-cluster bootstrap path. Contrast every pool and every reader.
    d={(r["clock"],r["panel"],r["rule"],r["pool"]):r for r in rows["envelopes"]}
    comparisons={(r["clock"],r["panel"],r["method"]):r for r in rows["paired"]}
    def eq(a,b):np.testing.assert_allclose(a,b,atol=1.e-13,rtol=1.e-10,equal_nan=True)
    if y is not None:
        for k,x in cpu.items():
            err=np.linalg.norm(x.astype(float)-y,axis=1)/4.
            raw=np.bincount(index.cluster,weights=err)
            eq(raw,blocks["cluster"][0,0,S.POS[k]])
            eq(np.bincount(index.slice,weights=err),blocks["slice"][0,0,S.POS[k]])
    for i,b in enumerate(A.CLOCKS):
        v={}
        for t,p in enumerate(A.PANELS):
            ix=index.strata[:,0]==t
            sums=blocks["slice"][i][:,:,ix].sum(-1)
            assert (sums[:,S.HOLD]>0).all()
            v[p]=sums/sums[:,S.HOLD:S.HOLD+1]
        for p,members in A.PANEL_GROUPS.items():
            v[p]=np.mean([v[q]for q in members],0)
        for p,x in v.items():
            scores=np.concatenate([x.mean(0,keepdims=True),x])
            vs=scores[:,S.MAIN]
            eq([comparisons[b,p,method]["ref"]for method in S.ALL],scores[0])
            for k,ids in B.IDS.items():
                choices=[("panel"if p in A.PANELS else "common",scores[:,ids].min(1))]
                if p not in A.PANELS:
                    per=[]
                    for q in A.PANEL_GROUPS[p]:
                        normalized=v[q][:,ids]
                        per.append(np.r_[normalized.mean(0).min(),normalized.min(1)])
                    choices.append(("perPanel",np.mean(per,0)))
                for how,best in choices:
                    r=d[b,p,how,k]
                    eq(r["risk"],vs[0])
                    eq(r["ref"],best[0])
                    eq(r["gain"],B.gain(vs[0],best[0]))
                    assert r["positive"]==np.count_nonzero(vs[1:]<best[1:])or np.any(np.isclose(vs[1:],best[1:]))
    assert len(rows["seed_risk"])==S.H*8*2*len(v)
    assert len(rows["sensing"])==S.V*S.P*16
    return True


def tables(index,blocks,doc=None,y=None,cpu=None):
    rows={}
    def put(k,row):
        if k in rows:assert list(rows[k][0])==list(row),k
        rows.setdefault(k,[]).append(row)
    B.evaluate(index,blocks,put)
    diagnostics(blocks,put)
    if doc:timings(doc,put)
    status=flags(rows,put)
    checks(rows,blocks,index,y,cpu)
    return rows,status


def serialize(rows):
    f=io.StringIO(newline="")
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({k:format(float(v),".13g")if isinstance(v,(float,np.floating,np.ndarray))else v
                    for k,v in row.items()})
    return f.getvalue().encode()


def run(repo,canonical,packet,request,archive,sha,script):
    proof=R.read(repo/"commitment"/"archive.json")
    doc,m,y,cpu,target=C.unpack(packet,request,canonical)
    assert C.check(R.read(repo/"commitment"/C.NAME))==proof["pin"]==canonical
    index=S.Index(m)
    header,blocks=S.fetch(archive,sha,index)
    assert not header.get("synthetic",False)
    for k,v in dict(code=C.CODE,script=script,mask=doc["release"]["file"],target=target,
                    commitment=canonical,request=request,files=16*len(A.MODELS)+4,
                    forecasts=16*len(A.TRAINED)+len(A.STATIC),replays=16*len(A.REPLAY)).items():
        assert header[k]==v
    out=repo/"report"
    rows,status=tables(index,blocks,doc,y,cpu)
    out.mkdir(exist_ok=True)
    pins={}
    for k,v in rows.items():
        data=serialize(v)
        R.put(out/(k+".csv"),data)
        pins[k]=dict(length=len(v),digest=R.sha(data))
    receipt=dict(digest=sha,file=archive.name,header=header,pins=pins,flags=status)
    R.put(repo/"return.json",R.encode(receipt)+b"\n")
    print("verified",R.pin(receipt),status,flush=True)
    return rows,status
