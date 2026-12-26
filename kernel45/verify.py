"""NumPy counterpart of the inference reader. No Torch dependency."""
import numpy as np
from design43 import records as R
from . import protocol as P


def path(root,group,slot,key,clock):
    assert group in P.SIZES
    return root/"outputs"/group/str(slot)/(key+"_"+clock)


def check(data,key,n):
    names=P.columns(key)
    a=data["pred"]
    assert a.shape==(len(names),n,16)and a.dtype==np.float32
    if key in P.STATIC:
        assert set(data)=={"pred"}
    else:
        assert set(data)=={"pred","plan","confidence"}
        u=data["plan"]
        p=data["confidence"]
        assert p.shape==(n,2) and p.dtype==np.float32
        assert u.dtype==np.uint8 and u.shape==(len(names),n)and u.max()<=3
        if key in P.FEATURED:
            assert np.array_equal(u[0]//2,u[1]//2)
            for j in range(4):assert (u[2+j]==j).all()
            if key==P.PRIMARY:assert (u[6:]==u[0]).all()
            b=a[2+u[0].astype(int),np.arange(n)]
            np.testing.assert_allclose(a[0],b,atol=2.e-6,rtol=2.e-5)
    assert all(np.isfinite(x).all()for x in data.values())


def read(stem,key,n,expected=None):
    p=stem.with_suffix(".npz")
    record=R.read(stem.with_suffix(".json"))
    assert record["key"]==key and record["rows"]==n
    if expected is not None:assert expected==record
    assert R.checksum(p)==record["file"] and p.stat().st_size==record["size"]
    with np.load(p,allow_pickle=False)as z:
        data={k:z[k]for k in z.files}
    check(data,key,n)
    return data,record



CODE="a38281a1e1b8cecb7b577db8012299694ad96e06694260f7a97575ca687dc2f8"
PROTOCOL="0df053a147a6beff1a9247fc30306ba9639ce91548405a5edb3eb6f9f4328d14"


def training(home,doc):
    assert R.pin(P.manifest())==PROTOCOL
    assert R.checksum(home/("src"+CODE[:10])/"pins.sha256")==CODE
    root=home/("job"+CODE[:10])
    shared=home/("job"+P.SOURCE[:10])/"shared"/"bank.npy"
    source=R.checksum(shared)
    inputs={}
    for g,h in P.CODES.items():
        inputs[g]=R.checksum(home/("job"+h[:10])/"access"/"readings.npy")
        assert inputs[g]==doc[g]["readings"] and source==doc[g]["source"]
    gpu=[]
    fits={}
    for i,seed in enumerate(P.SEEDS):
        d=R.read(root/f"gpu{i}.json")
        assert d["slot"]==i and d["source"]==source and d["code"]==CODE
        assert "A800"in d["gpu"][1] and d["gpu"][0]==doc["h43"]["gpu"][i]["gpu"][0]
        gpu.append(d)
        a=R.read(root/"out"/str(i)/"complete.json")
        assert a==dict(source=source,code=CODE,slot=i,readings=inputs,models=list(P.schedule(i)))
        ref=doc["h43"]["fits"][f"Conv_{i}"]["clock"]["draw"]
        for k in P.FIT:
            stem=root/"models"/f"{k}_{i}"
            rec=R.read(stem.with_suffix(".json"))
            assert rec["model"]==k and rec["slot"]==i and rec["gpu"][0]==d["gpu"][0]
            assert rec["source"]==source and rec["code"]==CODE
            assert rec["weights"]==R.checksum(stem.with_suffix(".pt"))
            stat=rec["clock"]
            assert stat["seed"]==seed and stat["draw"]==ref and stat["average"]
            assert all(stat[f]==v for f,v in P.BUDGET.items())
            seq=stat["history"]
            cap=stat["limit"]
            fixed=stat["fixed"]
            q=stat["quantum"]
            assert all(t>0. and r==(j+1)*q and (j==0 or t>seq[j-1][1])for j,(r,t)in enumerate(seq))
            assert seq[-1][0]>=fixed and seq[-1][1]>cap and seq[-1][0]<=stat["maximum"]
            assert stat["used"]==dict(time=[w for w in seq if w[1]<=cap][-1],fixed=seq[fixed//q-1])
            assert [u[0]for u in rec["checks"]]==list(P.CLOCKS)
            assert all(np.isfinite(u[1:]).all() for u in rec["checks"])
            fits[stem.name]=rec
        print("weights",i,len(fits),flush=True)
    assert len({a["gpu"][0]for a in gpu})==8
    assert len(list((root/"models").glob("*.json")))==len(fits)==96
    assert len(list((root/"outputs").glob("*/*/*.npz")))==400
    return root,dict(code=CODE,protocol=PROTOCOL,source=source,readings=inputs,
                     gpu=gpu,fits=fits,influence=R.read(root/"influence.json"),files={})


def lookup(root,header,g,i,k,c):
    data,meta=read(path(root,g,i,k,c),k,P.SIZES[g])
    for name,v in dict(source=header["source"],code=CODE,group=g,clock=c,
                       readings=header["readings"][g],slot=i).items():
        assert meta[name]==v
    if c=="static":
        assert k==P.STATIC[i] and 0<meta["control"]["fit"]<=P.BUDGET["limit"]
        assert meta["control"]["cap"]==(2,8)[i//4] and meta["control"]["method"]==P.CLASSICAL[i%4]
        assert meta["times"]>0
    else:
        assert meta["weights"]==header["fits"][k+"_"+str(i)]["weights"]
        assert set(meta["times"])==set(P.columns(k))and min(meta["times"].values())>0
    tag=g+"_"+R.identifier(i,k,c)
    assert tag not in header["files"]
    header["files"][tag]=meta
    return data
