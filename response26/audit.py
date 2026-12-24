"""Receipt and allocation checks on a host with NumPy and no torch.

Scoring is deliberately a separate operation. Training references are
checked a second time on the workstation against the prior commitments.
"""
from pathlib import Path
import json, hashlib, csv, zipfile, sys
import numpy as np
from continuum25 import measure as A, isolation_check as B
from . import plan as P, exterior as X
Q,R,H,I = P.Q,P.R,P.H,P.I
PUBLIC="e95ff5ca5fc94a18ffea4bc9fb550a54be822767cd679bbbd1238d4f32c2c355"
PAIRED="097c6d89085cf8f2744b5048024cbb34b60f1786de75165efdafa06f93add4d6"
FORMAT="H26-1"
RECORD="all_predictions26.json"
TIMES=("load","cal_pass","cal_fit","predict","adjustment")
SHARED=R.NAMES
C=P.CLOCKS


def order():
    # Physical and intervention labels never enter this inverse shuffle.
    r=np.argsort(Q.order())
    v=np.r_[r[:Q.PUBLIC][X.RESTORE],r[Q.PUBLIC:]]
    assert np.array_equal(np.sort(v),np.arange(Q.TOTAL))
    return v


def verify(fields,arm,size=Q.TOTAL):
    shapes=dict(deep=(size,16),factor=(size,),strip=(min(size,Q.PUBLIC),160))
    if arm in P.ADDED:
        shapes.update(logits=(size,9),base=(size,16),update=(size,16))
    if arm==P.NOMINEE:
        shapes.update(features=(size,54),law=(min(size,Q.PUBLIC),547),baseline=(min(size,Q.PUBLIC),160))
    assert set(shapes)==set(fields)
    for k,shape in shapes.items():
        assert fields[k].shape==shape and np.isfinite(fields[k]).all(),(k,fields[k].shape)
    assert np.array_equal(fields["strip"][:,I.CORE],fields["deep"][:min(size,Q.PUBLIC)])
    assert (fields["factor"]>=0).all() and (fields["factor"]<=1.5).all()
    if arm in P.ADDED:
        np.testing.assert_allclose(fields["update"]+fields["base"],fields["deep"],
                                   atol=1.e-6,rtol=1.e-5)
    if arm==P.NOMINEE:
        assert np.array_equal(fields["baseline"][:,I.CORE],fields["base"][:min(size,Q.PUBLIC)])
        assert np.array_equal(fields["features"][:,0],fields["factor"])
        a=fields['law'][:,-3:]
        assert (a>=0.).all() and (a[:,-1]<=1.).all() and (a[:,0]>0.).all()
        assert np.all((fields["features"][:,2:]>=0)&(fields["features"][:,2:]<=1))


def stamp(file):
    return H.checksum(file)


def inputs(home):
    return {m:I.tag(Q.joint(home,m,PUBLIC,PAIRED)) for m in P.MODES}


def mask(home):
    a,b=[Q.joint(home,m,PUBLIC,PAIRED)[order(),:16] for m in P.MODES]
    assert np.array_equal(a,b) and len(a)==Q.TOTAL
    return H.choice(a)


def names():
    P.check()
    base={R.key(*item,b) for j,r,item,b in P.inventory()}
    numeric={m+"_"+a+".npz" for m in P.MODES for a in R.NUMERIC}
    training={f"{m}_{s}_{a}.json" for j,r,(m,a,s),b in P.inventory()}
    assert len(training)==P.NFORECAST//2 and len(base)==P.NFORECAST
    return ({k+".npz" for k in base}|numeric,{k+".json" for k in base},training,numeric)


def clock(q):
    t=q["clock"]
    assert (t["limit"],t["fixed"],t["maximum"],t["lr"],t["batch"],t["seed"],t["quantum"])==(
            300.,32768,262144,.00034,128,q["seed"],512)
    seq=t["history"]
    assert len(seq)<=512 and [v[0] for v in seq]==list(range(512,512*(len(seq)+1),512))
    assert np.min(np.diff([0.]+[u[1]for u in seq]))>0. and seq[-1][1]>300.
    chosen={"time":max(v for v in seq if v[1]<=300.),"fixed":seq[63]}
    assert t["used"]==chosen and seq[-1][0]==max(32768,chosen["time"][0]+512)
    assert np.isfinite([*np.asarray(seq).ravel(),t["final_loss"]]).all()
    assert 0<t["init"]<=t["setup"]<seq[0][1]
    assert 0<seq[-1][1]<q["end"]-q["start"]+.1
    assert t["parameters"]>0 and q["peak"]>0 and len(t["draw"])==64
    return chosen


def inspect(q,slot,index,item,code):
    m,a,s=item
    assert tuple(q[k] for k in ("mode","arm","seed","slot","index"))==(*item,slot,index)
    assert q["code"]==(H.TRAIN if a in SHARED else code) and "A800" in q["device"]
    assert set(q["checks"])==set(q["weights"])==set(C)
    assert all(len(v)==64 for v in q["weights"].values())
    source=q["source"]
    assert set(source)==set(I.FAMILIES)|{"positions"}
    assert source["positions"]==I.tag(I.arrays()[m])
    for k in I.FAMILIES:
        shape,h=source[k]
        n=8*1408*(80 if k=="plume" else 128)
        assert shape==[n,4,235] and len(h)==64
    probes={b:B.diagnostic(q["checks"][b]) for b in C}
    return clock(q),probes,A.ident(json.dumps(source,sort_keys=True).encode())


def header(code,local,x,fields,records,training,analytic):
    return dict(schema=FORMAT,public=PUBLIC,paired=PAIRED,old=H.TRAIN,code=code,
                local=local,inputs=x,files=fields,records=records,training=training,analytic=analytic)


def check(doc,code,local):
    assert len(local)==len(code)==64
    first=header(code,local,doc["inputs"],doc["files"],doc["records"],doc["training"],doc["analytic"])
    assert doc==first
    assert set(doc["inputs"])==set(P.MODES)
    for k,expected in zip(("files","records","training","analytic"),names()):
        assert set(doc[k])==expected
        if k!="analytic":
            assert all(len(a)==64 for a in doc[k].values())
        else:
            assert all(len(a)==3 and min(a.values())>0 and np.isfinite(list(a.values())).all()
                       for a in doc[k].values())
    return doc


def validate(d,item,b,q,train,seen,x,code):
    m,a,s=item
    want=dict(code=code,slot=q["slot"],index=q["index"],train=train,budget=b,arm=a,
              mode=m,seed=s,input=x[m],cal=seen.setdefault(m,d["cal"]),weights=q["weights"][b])
    assert all(d[k]==v for k,v in want.items())
    assert len(d["cal"])==64 and len(d["data"])==64
    assert all(np.isfinite(d[k]) and d[k]>0 for k in TIMES)
    assert np.asarray(d["rate"]).shape==(2,5)


def check_law(d):
    from . import evidence as E
    w,l,g,amp,t=E.split(d['law'])
    assert np.array_equal(l.reshape(-1,5,4,2,4)[:,:,2],l.reshape(-1,5,4,2,4)[:,:,3])
    # The evaluation path is fp32, with an unordered reduction on the GPU.
    # This independent NumPy contraction uses exact orthonormal rotations.
    p=E.reproduce(d["law"],d["strip"])
    delta=np.abs(d["features"][:len(p),29:49]-p)
    assert delta.max()<3.e-4
    return float(delta.max())


def seal(home,code,local):
    root=P.predict_root(home,code)
    extra=P.fit_root(home,code)
    want,logs,fits,numeric=names()
    for pat,expected in (("*.npz",want),("*.json",logs)):
        assert {p.name for p in root.glob(pat)}==expected
    added={f"{m}_{s}_{a}.json"for j,i,(m,a,s),b in P.inventory() if a in P.ADDED}
    assert {p.name for p in extra.glob("*.json")}==added
    assert len(list(extra.glob("*.pt")))==len(added)*2
    x=inputs(home)
    seen,draws,sources,files,records,training={},{},{},{},{},{}
    for h,(j,i,item,b) in enumerate(P.inventory()):
        m,a,s=item
        name=R.key(*item,b)
        f=root/(name+".npz")
        p=root/(name+".json")
        t=P.record(home,code,item)
        q=json.loads(t.read_bytes())
        if b==C[0]:
            inspect(q,j,i,item,code)
            assert draws.setdefault(s,q["clock"]["draw"])==q["clock"]["draw"]
            assert sources.setdefault(m,q["source"])==q["source"]
            training[t.name]=stamp(t)
        assert training[t.name]==stamp(t)
        d=json.loads(p.read_bytes())
        validate(d,item,b,q,training[t.name],seen,x,code)
        assert stamp(t.with_suffix("."+b+".pt"))==d["weights"]
        assert stamp(f)==d["data"]
        with np.load(f,allow_pickle=False) as bundle:
            values={k:bundle[k] for k in bundle.files}
        verify(values,a)
        if a==P.NOMINEE:
            print("independent probability check",m,s,b,check_law(values),flush=True)
        for k,v in values.items():
            assert v.dtype==np.dtype("f8" if k in ("update","factor","features") else "f4")
        files[f.name]=d["data"]
        records[p.name]=stamp(p)
        if (h+1)%160==0:
            print("checked",h+1,flush=True)
    assert len(draws)==len(set(draws.values()))==8 and len(sources)==2
    costs={}
    for m in P.MODES:
        for k in R.NUMERIC:
            f=root/(m+"_"+k+".npz")
            with np.load(f,allow_pickle=False) as data:
                assert str(data["mode"])==m and str(data["arm"])==k
                assert str(data["code"])==code and str(data["input"])==x[m]
                assert data["output"].shape==(Q.TOTAL,16) and np.isfinite(data["output"]).all()
                assert json.loads(str(data["source"]))==dict(sources[m],cal=seen[m])
                costs[f.name]={key:float(data[key]) for key in ("setup","training","seconds")}
            files[f.name]=stamp(f)
    doc=header(code,local,x,files,records,training,costs)
    return check(doc,code,local)


def pack(home,code,local,path):
    d=seal(home,code,local)
    pin=H.receipt(home/RECORD,d)
    root=P.predict_root(home,code)
    extra=P.fit_root(home,code)
    with zipfile.ZipFile(path,"x",8) as z:
        z.write(home/RECORD,RECORD)
        for k,h in sorted(d["records"].items()):
            assert stamp(root/k)==h
            z.write(root/k,"logs/"+k)
        for k in sorted(extra.glob("*.json")):
            assert stamp(k)==d["training"][k.name]
            z.write(k,"fit/"+k.name)
        for j in range(8):
            name=f"meter{j}.csv"
            z.write(extra/name,"samples/"+name)
    print("committed",pin,len(d["files"]),path.stat().st_size,flush=True)
    return pin,stamp(path)


def audit(archive,sha,root,results,code,local):
    assert stamp(archive)==sha
    x=inputs(root)
    assert x==R.locked(P.SRC/"local.json",local)["inputs"]
    parent=results.parents[1]/"continuum25"/"results" if results.name=="results" else None
    if parent is None or not (parent/"training"/"identity.csv").is_file():
        parent=R.SRC/"results"
    def read_from(f):
        with f.open(newline="",encoding="utf8") as h:
            return list(csv.DictReader(h))
    previous=read_from(parent/"training"/"identity.csv")
    old=dict(((r["mode"],r["arm"],int(r["seed"])),r) for r in previous)
    assert len(previous)==len(old)==704
    prevcal={}
    for r in read_from(parent/"prediction"/"times.csv"):
        assert prevcal.setdefault(r["mode"],r["cal"])==r["cal"]
    assert set(prevcal)==set(P.MODES)
    draws,sources={},{}
    for t in previous:
        assert draws.setdefault(int(t["seed"]),t["draw"])==t["draw"]
        assert sources.setdefault(t["mode"],t["source"])==t["source"]
    assert len(set(draws.values()))==8 and len(sources)==2
    receipts,probes,times,util,costs=[],[],[],[],[]
    with zipfile.ZipFile(archive) as z:
        expected=names()
        keep={f"{m}_{s}_{a}.json" for j,i,(m,a,s),b in P.inventory() if a in P.ADDED}
        keys=({"fit/"+k for k in keep}|{"logs/"+k for k in expected[1]}|
              {f"samples/meter{j}.csv" for j in range(8)}|{RECORD})
        assert set(z.namelist())==keys and len(z.namelist())==len(keys) and not z.testzip()
        raw=z.read(RECORD)
        pin=A.ident(raw)
        doc=check(json.loads(raw),code,local)
        assert x==doc["inputs"]
        size,stops={},{}
        for j,i,item,b in P.inventory():
            m,a,s=item
            name=f"{m}_{s}_{a}.json"
            sha_t=doc["training"][name]
            info=dict(mode=m,arm=a,seed=s,slot=j,index=i)
            if a in SHARED:
                oldrow=old[item]
                assert sha_t==oldrow["sha"] and int(oldrow["slot"])==j and int(oldrow["index"])==i
                q=dict(**info,weights={k:oldrow["model_"+k] for k in C})
            else:
                train=z.read("fit/"+name)
                assert A.ident(train)==sha_t
                q=json.loads(train)
                pair,checks,digest=inspect(q,j,i,item,code)
                c=q["clock"]
                assert draws[s]==c["draw"] and sources[m]==digest
                assert size.setdefault((m,a),c["parameters"])==c["parameters"]
                if b==C[0]:
                    assert stops.get(j,0.)<=q["start"]+.1
                    stops[j]=q["end"]
                    receipts.append(dict(**info,model_time=q["weights"]["time"],
                        model_fixed=q["weights"]["fixed"],sha=sha_t,source=digest,
                        draw=c["draw"],version=q["version"],cuda=q["cuda"]))
                probes.append(dict(**info,budget=b,**checks[b]))
                n,t=pair[b]
                times.append(dict(**info,budget=b,steps=n,examples=128*12*n,
                    seconds=t,params=c["parameters"],setup=c["setup"],init=c["init"],
                    wall=q["end"]-q["start"],peak=q["peak"]))
            tag=R.key(*item,b)
            file=z.read("logs/"+tag+".json")
            d=json.loads(file)
            validate(d,item,b,q,sha_t,prevcal,x,code)
            assert A.ident(file)==doc["records"][tag+".json"]
            assert doc["files"][tag+".npz"]==d["data"]
            costs.append({k:d[k]for k in ("arm","mode","seed","budget","slot",*TIMES,"data","cal")})
        for j in range(8):
            rows=z.read(f"samples/meter{j}.csv").decode().splitlines()
            a=np.array([r.split(",") for r in rows if not r.startswith("miss")],float)
            assert a.shape[1]==5 and (a[:,1]==j%4).all() and np.isfinite(a).all()
            util.append(dict(slot=j,samples=len(a),missing=len(rows)-len(a),
                mean_util=a[:,2].mean(),median_util=np.median(a[:,2]),
                low_util=(a[:,2]<60).mean(),max_MiB=a[:,3].max(),W=a[:,4].mean()))
    assert len(costs)==P.NFORECAST and len(receipts)==P.FIT_COUNT
    assert len(probes)==len(times)==P.FIT_COUNT*2
    output=results/"commitment"
    output.mkdir(parents=True,exist_ok=True)
    for k,v in (("times",costs),("probes",probes),("telemetry",util),("identity",receipts),
                ("timing",times)):
        A.table(output/(k+".csv"),v)
    assert H.receipt(output/RECORD,doc)==pin
    (output/"archive.sha256").write_text(sha+"  "+archive.name+"\n",encoding="utf8")
    print("prediction pin",pin,"fits",len(receipts),"outputs",len(doc["files"]))
    print("mean GPU busy",np.mean([q["mean_util"]for q in util]))


if __name__=="__main__":
    audit(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]),*sys.argv[5:])
