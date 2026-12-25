"""Commit new predictions. Do not load any field targets in this module."""
from pathlib import Path
import json
import sys
import zipfile
import numpy as np
from response26 import audit as E
from continuum25 import geometry as G
from . import plan as A
P,R,H,I = A.P,A.R,A.H,A.I
VERSION = "H31_1"


def load(f,arm):
    with np.load(f,allow_pickle=False) as z:
        fields = {k:z[k] for k in z.files}
    shapes={"deep":(16,),"factor":(),"trust":(),"score":(),"confidence":(5,),
            "chance":(5,),"shade":(5,),"support":()}
    if arm in A.DETAIL:
        shapes["detail"]=(80,)
    if arm==A.PRIMARY:
        shapes.update(testimony=(136,),z=(128,),w=(128,),frame=(11,16),step=(19,),book=(66,))
    if arm in A.STRIP:
        shapes["strip"]=(160,)
    assert set(fields)==set(shapes)
    for k,v in fields.items():
        assert v.shape==(27808 if k=="book" else A.COUNT,*shapes[k]) and np.isfinite(v).all()
        assert v.dtype==np.dtype("i4" if k=="z" else "f4" if k in ("deep","strip","score") else "f8")
    if arm in A.STRIP:
        assert np.array_equal(fields["strip"][:,I.CORE],fields["deep"])
    assert (fields["factor"]>=0.).all()
    for name in ("trust","confidence","support","chance","shade"):
        assert ((fields[name]>=0.) & (fields[name]<=1.)).all()
    if arm in A.DETAIL:
        detail=fields["detail"]
        mass=detail[:,72:76]
        assert np.max(np.abs(mass.sum(1)-1.))<1.e-8
        assert mass.min()>-1.e-10 and mass.max()<1.+1.e-10
    return fields


def rawrate(d):
    q=np.asarray(d["raw_rate"],float)
    assert q.shape==(5,) and np.isfinite(q).all() and q.min()>=0. and q.max()<=1.


def check(doc):
    A.check()
    assert doc["version"] == VERSION and doc["upstream"] == A.WEIGHTS
    assert set(doc)==set(("version","code","upstream","public","local","input","cal",
                         "files","records","training","analytic","max_error"))
    assert 0 <= doc["max_error"] < 3.e-4
    assert all(len(doc[k])==64 for k in ("code","public","local","input","cal"))
    files,logs,numeric = A.names()
    fits = {f"{m}_{s}_{A.parent((m,a,s))[1]}.json" for _,_,_,(m,a,s),b in A.inventory()}
    for k,values in (("files",files),("records",logs),("training",fits)):
        assert set(doc[k])==values and all(len(v)==64 for v in doc[k].values())
    assert set(doc["analytic"]) == numeric
    assert all(set(item)=={"setup","training","seconds"} and min(item.values())>0
               and np.isfinite(list(item.values())).all() for item in doc["analytic"].values())
    return doc


def seal(home,code,public,local):
    A.check()
    root = A.outputs(home,code)
    files,logs,numeric = A.names()
    assert files == {f.name for f in root.glob("*.npz")}
    assert logs == {f.name for f in root.glob("*.json")}
    x = I.tag(A.transform(A.matrix(home,public)))
    calibration,training,prediction,records,costs = {},{},{},{},{}
    errors = []
    inputs = {A.MODE:x}
    source = None
    for j,(worker,slot,i,item,budget) in enumerate(A.inventory()):
        m,a,s = item
        tag = R.key(*item,budget)
        f = root/(tag+".npz")
        p = root/(tag+".json")
        model = A.record(home,code,item)
        q = json.loads(model.read_bytes())
        if budget==P.CLOCKS[0]:
            E.inspect(q,slot,i,A.parent(item),A.upstream(code,a))
            training[model.name] = H.checksum(model)
            if source is None:
                source = q["source"]
            assert source==q["source"]
        d = json.loads(p.read_bytes())
        assert training[model.name] == H.checksum(model)
        rawrate(d)
        E.validate(d,item,budget,q,training[model.name],calibration,inputs,code)
        assert d["worker"] == worker and d["data"] == H.checksum(f)
        fields = load(f,a)
        if a==A.PRIMARY:
            errors.append(check_projection(fields))
        prediction[f.name] = d["data"]
        records[p.name] = H.checksum(p)
        if j%160==159:
            print("checked",j+1,flush=True)
    for arm in R.NUMERIC:
        f = root/(A.MODE+"_"+arm+".npz")
        with np.load(f,allow_pickle=False) as z:
            assert str(z["mode"])==A.MODE and str(z["arm"])==arm
            assert str(z["code"])==code and str(z["input"])==x
            assert z["output"].shape==(A.COUNT,16) and np.isfinite(z["output"]).all()
            assert json.loads(str(z["source"]))==dict(source,cal=calibration[A.MODE])
            costs[f.name] = {k:float(z[k]) for k in ("setup","training","seconds")}
        prediction[f.name] = H.checksum(f)
    assert len(errors)==16
    return check(dict(version=VERSION,code=code,upstream=A.WEIGHTS,public=public,local=local,
                      input=x,cal=calibration[A.MODE],training=training,files=prediction,
                      records=records,analytic=costs,max_error=max(errors)))


def rownorm(v):
    return np.sqrt((v*v).sum(-1))


def check_projection(fields):
    """Rebuild the fitted action and its risk bounds in NumPy.

    The bank is stored once. Indices select the exact local loss atoms
    used by the GPU. A sparse independent refit checks the optimization
    path, and the gradient bound is checked on every prediction.
    """
    book=fields["book"]
    assert book.ndim==2 and book.shape[1]==66 and np.isfinite(book).all()
    j,k=np.triu_indices(11)
    index=np.empty((11,11),int)
    index[j,k]=index[k,j]=np.arange(66)
    gram=book[:,index]
    assert np.allclose(gram,gram.transpose(0,2,1),rtol=0.,atol=0.)
    assert np.min(np.linalg.eigvalsh(gram)[:,0]/(1.+np.trace(gram,axis1=1,axis2=2)))>=-2.e-10
    err=0.
    for i in range(0,len(fields["deep"]),80):
        f=slice(i,i+80)
        ix,w,mat,step,v=[fields[name][f]for name in ("z","w","frame","step","detail")]
        assert ix.dtype.kind in "iu" and ix.min()>=0 and ix.max()<len(book)
        assert np.diff(np.sort(ix,axis=1),axis=1).min()>0
        assert w.min()>=0. and np.max(np.abs(w.sum(1)-1.))<2.e-10
        assert np.all(np.diff(w,axis=1)<=1.e-12)
        G=gram[ix]
        u=step[:,:10]
        aperture=step[:,10:11]
        assert aperture.min()>=0. and aperture.max()<=1.
        x=(u[:,None]@mat[:,:10])[:,0]
        scale=v[:,76:77]
        assert scale.min()>0.
        p=(x+aperture*(mat[:,10]-x))*scale
        assert np.allclose(x*scale,v[:,16:32],rtol=3.e-9,atol=3.e-9)
        assert np.allclose(mat[:,10]*scale,v[:,32:48],rtol=3.e-9,atol=3.e-9)
        err=max(err,float(np.max(np.abs(p-fields["deep"][f])/(1.+np.abs(p)))))
        assert err<3.e-4
        dist=v[:,64]
        conc=(w*w).sum(1)
        reg=.013*(1.+3.*conc+.014*np.minimum(dist,24.))
        assert (dist>=0.).all() and (reg>0.).all()
        a=np.column_stack([u,np.ones(len(u))])
        D=(G@a[:,None,:,None])[...,0]
        r2=(D*a[:,None]).sum(-1).clip(min=0.)
        r0=np.sqrt(G[:,:,-1,-1].clip(min=0.))
        cost2=((D[:,:,:-1]-G[:,:,:-1,-1])*u[:,None]).sum(2).clip(min=0.)
        adv=(w*(r0-np.sqrt(r2))).sum(1)
        cost=(w*np.sqrt(cost2)).sum(1)
        assert np.all(np.abs(adv)<=cost+1.e-7*(1.+cost))
        pos=adv.clip(min=0.)
        threshold=pos/np.maximum(pos+cost,1.e-18)
        rad=np.sqrt(r2+.012**2)
        grad=((w/rad)[:,:,None]*D[:,:,:-1]).sum(1)+reg[:,None]*u
        gap=(grad*grad).sum(1)/(2.*reg)
        loss=(w*rad).sum(1)+.5*reg*(u*u).sum(1)
        start=(w*np.sqrt(r0*r0+.012**2)).sum(1)
        assert np.all(loss<=start+1.e-8*(1.+start))
        hit=(w*(r0>np.sqrt(r2))).sum(1)
        # Roundoff can change a strict comparison at a tie.
        slack=(w*(np.abs(r0-np.sqrt(r2))<2.e-9*(1.+r0))).sum(1)
        assert np.all(np.abs(hit-step[:,14])<slack+1.e-7)
        assert np.allclose(step[:,[11,12,15,16,17,18]],
                 np.stack([adv,cost,loss,start,gap,rownorm(grad)],1),rtol=8.e-6,atol=2.e-8)
        assert np.allclose(step[:,13]*(pos+cost),pos,rtol=5.e-6,atol=2.e-8)
        keep=cost>1.e-7
        assert np.allclose(step[keep,13],threshold[keep],atol=.0001,rtol=.0001)
        assert np.allclose(v[:,65:67],np.stack([conc,reg],1),rtol=1.e-9,atol=1.e-10)
        assert np.array_equal(v[:,67:72],step[:,[11,12,13,14,17]])
        mass=np.stack([np.abs(u[:,cols]).sum(1)for cols in
                          ([0,7,8],[2,3,6,9],[4,5],[1])],1)+1.e-12
        assert np.allclose(v[:,72:76],mass/mass.sum(1,keepdims=True),rtol=1.e-8,atol=1.e-9)
        trial=np.eye(11)[-1].copy()
        for _ in range(13):
            ratio=w[0]/np.sqrt(((G[0]@trial)*trial).sum(-1).clip(min=0.)+.012**2)
            A0=np.einsum("i,ijk->jk",ratio,G[0])
            trial[:-1]=np.linalg.solve(A0[:-1,:-1]+reg[0]*np.eye(10),-A0[:-1,-1])
        assert np.allclose(trial,a[0],rtol=2.e-6,atol=2.e-7)
    return err


def pack(home,code,public,local,path):
    doc = seal(home,code,public,local)
    pin = H.receipt(home/A.RECORD,doc)
    root = A.outputs(home,code)
    if not path.exists():
        with zipfile.ZipFile(path,"x",8) as z:
            z.write(home/A.RECORD,A.RECORD)
            for slot in range(8):
                for t in A.training(slot):
                    m=A.record(home,code,t)
                    assert H.checksum(m)==doc["training"][m.name]
                    z.write(m,"fit/"+m.name)
                z.write(P.fit_root(home,code)/f"meter{slot}.csv",f"samples/meter{slot}.csv")
                for name in ("resolve","decide"):
                    f=home/f"{name}{slot}.log"
                    assert f.read_text().splitlines()[-1].startswith(f"finished {slot} ")
                    z.write(f,"log/"+f.name)
            for k,h in sorted(doc["records"].items()):
                assert H.checksum(root/k)==h
                z.write(root/k,k)
    print("commitment",pin,len(doc["files"]),path.stat().st_size,flush=True)
    return pin,H.checksum(path)


def audit(path,digest,manifest,code,local,output,parent):
    from escape30 import audit as prev
    h30=Path(prev.__file__).resolve().parent/"commitment"
    h29=h30.parents[1]/"inverse29"/"commitment"
    h28=h29.parents[1]/"transport28"/"commitment"
    older=prev.check(json.loads((h30/A.Z.RECORD).read_bytes()))
    assert older["code"]==A.OLD
    assert H.checksum(path)==digest
    prior = json.loads((parent/E.RECORD).read_bytes())
    E.check(prior,A.WEIGHTS,prior["local"])
    local_doc = R.locked(manifest/"local.json",local)
    priordata = G_csv(parent/"times.csv")
    cals = {q["cal"] for q in priordata if q["mode"]==A.MODE}
    identities = {}
    for folder in (parent, R.SRC/"results"/"training",h28,h29,h30):
        for q in G_csv(folder/"identity.csv"):
            if q["mode"]==A.MODE:
                name = q["mode"]+"_"+q["seed"]+"_"+q["arm"]+".json"
                assert name not in identities
                identities[name] = q
    assert len(cals)==1 and len(identities)==1392
    draws={}; sources=set()
    for row in identities.values():
        assert draws.setdefault(int(row["seed"]),row["draw"])==row["draw"]
        sources.add(row["source"])
    assert len(set(draws.values()))==8 and len(sources)==1
    new={f"{m}_{s}_{a}.json"for j in range(8)for m,a,s in A.training(j)}
    keep={f"fit/{k}"for k in new}|{f"samples/meter{j}.csv" for j in range(8)}
    keep.update(f"log/{k}{j}.log"for k in ("resolve","decide") for j in range(8))
    receipts,probes,training,util,times=[],[],[],[],[]
    augmented=None
    starts={}
    sizes={}
    shared=None
    extra=[]
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        raw = z.read(A.RECORD)
        doc = check(json.loads(raw))
        assert sorted(z.namelist())==sorted([A.RECORD,*doc["records"],*keep])
        assert doc["code"]==code and doc["local"]==local and doc["cal"] in cals
        assert doc["public"]==local_doc["public"] and doc["input"]==local_doc["input"]
        assert {k:v for k,v in doc["training"].items()if k in identities}=={
                k:v for k,v in older["training"].items() if k in identities}
        assert len(doc["training"])==1392+len(new)
        for j in range(8):
            rows=z.read(f"samples/meter{j}.csv").decode().splitlines()
            a=np.array([r.split(",") for r in rows if not r.startswith("miss")],float)
            assert a.shape[1]==5 and (a[:,1]==j%4).all() and np.isfinite(a).all()
            util.append(dict(slot=j,samples=len(a),missing=len(rows)-len(a),
                mean_util=a[:,2].mean(),median_util=np.median(a[:,2]),
                low_util=(a[:,2]<60).mean(),max_MiB=a[:,3].max(),W=a[:,4].mean()))
            for k,n in (("resolve",len(A.ADDED)),("decide",0)):
                log=z.read(f"log/{k}{j}.log").decode().splitlines()
                assert log[-1].startswith(f"finished {j} {n} [] ")
        for worker,j,i,item,b in A.inventory():
            m,a,s = item
            name = f"{m}_{s}_{A.parent(item)[1]}.json"
            if name in new and a in A.ADDED:
                record=z.read("fit/"+name)
                d=json.loads(record)
                clock,checks,h=E.inspect(d,j,i,item,code)
                c=d["clock"]
                assert c["average"] is True
                assert draws[s]==c["draw"] and h in sources
                assert d["mixsecs"]>0 and set(d["augmented"])==set(I.FAMILIES)
                if augmented is None:augmented=d["augmented"]
                assert all(len(v)==64 for v in augmented.values())
                assert d["augmented"]==augmented
                assert sizes.setdefault(a,c["parameters"])==c["parameters"]
                info=dict(mode=m,arm=a,seed=s,slot=j,index=i)
                if b==P.CLOCKS[0]:
                    assert starts.get(j,0.)<=d["start"]+.1
                    starts[j]=d["end"]
                    identities[name]=dict(**info,model_time=d["weights"]["time"],
                        model_fixed=d["weights"]["fixed"],sha=E.A.ident(record),source=h,
                        draw=c["draw"],version=d["version"],cuda=d["cuda"])
                    receipts.append(identities[name])
                probes.append(dict(**info,budget=b,**checks[b]))
                n,t=clock[b]
                training.append(dict(**info,budget=b,steps=n,examples=128*12*n,
                    seconds=t,params=c["parameters"],setup=c["setup"],init=c["init"],
                    wall=d["end"]-d["start"],peak=d["peak"],mix=d["mixsecs"]))
            q = identities[name]
            assert q["sha"]==doc["training"][name] and int(q["slot"])==j and int(q["index"])==i
            tag = R.key(*item,b)
            data = z.read(tag+".json")
            d = json.loads(data)
            assert d["worker"]==worker and E.A.ident(data)==doc["records"][tag+".json"]
            assert d["data"]==doc["files"][tag+".npz"]
            meta = dict(slot=j,index=i,weights={k:q["model_"+k] for k in P.CLOCKS})
            rawrate(d)
            E.validate(d,item,b,meta,q["sha"],{m:doc["cal"]},{m:doc["input"]},code)
            times.append({k:d[k] for k in ("arm","mode","seed","budget","slot","worker",
                                            *E.TIMES,"data","cal")})
            times[-1]["source_probability"]=d["raw_rate"][0]
            if a in A.COMPARATORS:
                if shared is None:
                    shared=d["simulated"]
                assert shared==d["simulated"] and len(shared)==64
                assert (d["decision"],d["validation"])==(27808,27808)
                iso=np.asarray(d["isolation"])
                assert iso.shape==(3,2) and np.isfinite(iso).all() and iso.max()<=.0003
                costs={k:d[k] for k in ("shared_setup","shared_cal","shared_query")}
                assert all(np.isfinite(v) and v>0. for v in costs.values())
                extra.append(dict(arm=a,budget=b,seed=s,worker=worker,simulated=shared,
                    decision=d["decision"],validation=d["validation"],
                    permute=iso[0].max(),replicate=iso[1].max(),single=iso[2].max(),
                    load=d["load"],learn=d["cal_pass"]+d["cal_fit"],test=d["predict"]+d["adjustment"],
                    **costs))
    assert len(times)==A.SIZE and len(receipts)==len(new)
    assert len(training)==len(probes)==2*len(new)
    for k,r in (("identity",receipts),("timing",training),("telemetry",util),("probes",probes)):
        G.table(output/(k+".csv"),r)
    pin = H.receipt(output/A.RECORD,doc)
    assert pin==E.A.ident(raw)
    assert len(extra)==len(A.COMPARATORS)*len(P.SEEDS)*len(P.CLOCKS)
    G.table(output/"shared.csv",extra)
    G.table(output/"times.csv",times)
    H.receipt(output/"archive.json",dict(file=path.name,digest=digest,pin=pin))
    print("committed",pin,len(doc["files"]),flush=True)


def G_csv(path):
    import csv
    with path.open(encoding="utf8",newline="") as h:
        return list(csv.DictReader(h))


if __name__=="__main__":
    archive,sha,dest,code,local = sys.argv[1:]
    folder = Path(dest)
    audit(Path(archive),sha,folder/"sources",code,local,
          folder/"commitment",P.SRC/"results"/"commitment")
