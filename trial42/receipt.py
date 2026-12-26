"""Check and commit predictions with the observation file only.

Both validation and the second read by the scorer run with NumPy
alone, on the storage host. No SSH or platform credentials in receipts.
"""
import hashlib,json,zipfile,time,io
from pathlib import Path
import numpy as np
from . import experiment as A

META=("code","source","readings","records")
CORE=np.array([i for i in range(120,160)if 3<=i%10<=6])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checksum(path):
    h=hashlib.sha256()
    with path.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()


def encode(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def pin(obj):
    return sha(encode(obj))


def read(f):return json.loads(f.read_bytes())


def digest(h):
    assert type(h)==str and len(h)==64 and all(x in "0123456789abcdef" for x in h)
    return h


def identity(a,common):
    for key in META:
        if key in common:assert a[key]==common[key],key
    assert isinstance(a["slot"],int)and 0<=a["slot"]<8
    if "gpu"in a:
        g=a["gpu"]
        assert len(g[0])==16 and "A800"in g[1] and g[2]>=0 and 0<=g[3]<=100


def verify_fit(a,common):
    seq=a["clock"]
    assert a["model"]in A.MODELS and a["parameters"]==A.BUDGET
    identity(a,{k:common[k]for k in ("code","source")})
    assert seq["seed"]==A.SEEDS[a["slot"]]
    digest(a["weights"])
    digest(seq["draw"])
    assert seq["batch"]==128 and seq["limit"]==300. and seq["fixed"]==32768
    assert seq["average"] and seq["quantum"]==512 and seq["lr"]==.00041
    assert seq["parameters"]>0 and a["peak"]>0
    assert len(a["checks"])==2 and all(j[2]<.0005 for j in a["checks"])
    v=seq["history"]
    assert v[-1][0]>=32768 and v[-1][1]>300.
    assert seq["used"]["time"]==[q for q in v if q[1]<=300.][-1]
    assert seq["used"]["fixed"]==[q for q in v if q[0]==32768][0]
    assert all(k==512*(i+1)and t>0. and (not i or t>v[i-1][1])for i,(k,t)in enumerate(v))
    assert a["total"]>=a["seconds"]-.01 and a["seconds"]>=v[-1][1]-.05


def verify_out(a,common):
    identity(a,common)
    k=a["model"]
    assert list(A.columns(k))==a["columns"]
    digest(a["digest"])
    assert all(np.isfinite(v)and v>=0. for v in a["seconds"].values())
    assert all(np.isfinite(v)and v>0. for v in a["ref"].values())
    assert set(a["maxima"])==set(A.columns(k)+A.STAT+(("Strip",)if k in A.MODELS else A.AUX if k=="Free"else ()))
    assert all(np.isfinite(v)and v>=0. for v in a["maxima"].values())


def read_forecast(path,info):
    k=info["model"]
    assert checksum(path)==info["digest"]
    with np.load(path,allow_pickle=False)as z:
        assert len(z.files)==len(info["maxima"]) and set(z.files)==set(info["maxima"])
        d={j:z[j]for j in z.files}
    for j,v in d.items():
        size=A.SIZES.get(j,16)
        assert v.shape==(A.RECORDS,size)and np.isfinite(v).all(),(k,j)
        assert v.dtype==(np.float32 if j=="Strip"else np.float64)
        assert np.abs(v).max()==info["maxima"][j]
    if k in A.MODELS:
        assert np.array_equal(d["Native"],d["Strip"][:,CORE])
    v=d["Full"].reshape(-1,4,4)
    m=v.mean((1,2),keepdims=True)
    x=v.mean(2,keepdims=True)
    y=v.mean(1,keepdims=True)
    for j,t in ((0,"Margin"),(9,"Hard")):
        a=d["Scale"][:,j:j+9]
        assert a[:,:4].min()>=-.45 and a[:,:4].max()<=1.6
        assert a[:,4].min()>=0. and a[:,4].max()<=1.+1.e-9
        assert a[:,7:].min()>=0. and a[:,8].max()<=.49
        z=sum(b[:,None,None]*h for b,h in zip(a[:,:4].T,(m,x-m,y-m,v-x-y+m)))
        np.testing.assert_allclose(z.reshape(-1,16),d[t],rtol=5.e-10,atol=max(2.e-14,np.max(np.abs(v))*1.e-13))
    a=d["Certificate"]
    assert a[:,:4].min()>=-.600000001 and a[:,:4].max()<=1.520000001
    assert a[:,4].min()>=0. and a[:,4].max()<=1.+1.e-9
    assert a[:,7:].min()>=-1.e-9 and a[:,8].max()<=.401
    assert a[:,10].min()>=.999999 and a[:,10].max()<=144.00001
    assert (a[a[:,7]==0.,:4]==0.).all()
    z=sum(b[:,None,None]*h for b,h in zip(a[:,:4].T,(m,x-m,y-m,v-x-y+m)))
    eps=max(2.e-14,np.max(np.abs(v))*1.e-13)
    np.testing.assert_allclose(z.reshape(-1,16),d["Supported"],rtol=5.e-10,atol=eps)
    conf=d["Confidence"]
    assert np.all((conf[:,:3]>=-1.e-9)&(conf[:,:3]<=1.+1.e-9))
    assert np.all(np.isin(conf[:,3],[0.,.16,.38,.62,.82,1.,1.12]))
    assert np.all(np.isin(conf[:,[4,12,13]],[0.,1.]))
    assert conf[:,10].min()>=0. and conf[:,11].min()>.99999 and conf[:,11].max()<=128.0001
    np.testing.assert_array_equal(d["Select"],d["Combined"]*conf[:,4:5])
    np.testing.assert_allclose(d["Caution"],d["Combined"]*conf[:,3:4],rtol=1.e-14,atol=1.e-22)
    assert (conf[:,9]>=-1.e-9).all()
    if k!="Free":
        old=conf[:,12]==0.
        assert np.array_equal(d["Native"][old],d["Combined"][old])
        old=conf[:,13]==0.
        assert np.array_equal(d["Native"][old],d["Pedestal"][old])
    if k=="Free":
        s,t,h=d["Burst"],d["Background"],d["Profile"]
        assert np.all(np.abs(h[:,3])<=.04)
        assert np.array_equal(conf[:,12],(s[:,0]>.94)&(h[:,0]>.999)&(h[:,1]<72.))
        assert np.array_equal(conf[:,13],(s[:,0]>.94)&(t[:,0]>.999)&(t[:,-1]>0.))
        assert np.array_equal(d["ExactFront"],d["Combined"]*conf[:,12:13])
        assert np.array_equal(d["BroadFront"],d["Pedestal"]*conf[:,13:14])
        for h in (0,9):
            assert np.all(d["Fit"][:,h+1]>=d["Fit"][:,h]-1.e-9)
    prob=d["Evidence"][:,[0,7,11]]
    assert np.all((prob>=-1.e-9)&(prob<=1.+1.e-9))
    for j,t in ((6,"Verify"),(10,"Robust")):
        v=d["Evidence"][:,j:j+1]
        np.testing.assert_allclose(d["Full"]*v,d[t],rtol=2.e-12,atol=1.e-24)
        assert v.min()>=0. and v.max()<=1.75
    return d


def keys():
    for i,k,b in A.files():
        yield (i,k,b),f"out/{i}/{k}_{b}"


def verify(doc):
    common=doc["common"]
    assert doc["protocol"]==A.manifest()
    assert common["records"]==A.RECORDS
    for k in ("code","source","readings"):digest(common[k])
    assert len(doc["sources"])==61 and all(digest(h)for h in doc["sources"].values())
    assert len(doc["nodes"])==len(doc["done"])==8
    assert len(doc["fits"])==8*len(A.MODELS)
    assert len(doc["out"])==len(list(A.files()))==16*len(A.MODELS)+4
    seedplans=set()
    cards=set()
    for slot,v in enumerate(doc["nodes"]):
        identity(v,{"code":A.BEFORE})
        assert v["slot"]==slot and v["digest"]==common["source"]
        assert v["counts"]==list(A.FAMILIES)
        card=v["gpu"][0]
        cards.add(card)
        e=doc["done"][slot]
        identity(e,common)
        assert e["plans"]==[list(pair)for pair in A.plans(slot)]
        assert e["slot"]==slot and e["gpu"][0]==card
        assert e["n"]==e["m"]==16512 and len(set(e["names"]))==86
        assert digest(v["bank"])==doc["nodes"][0]["bank"]
        assert digest(e["partition"])==doc["done"][0]["partition"]
        assert e["names"]==doc["done"][0]["names"]
        draws=set()
        for k in A.MODELS:
            a=doc["fits"][f"{k}_{slot}"]
            assert (a["slot"],a["model"])==(slot,k)and a["gpu"][0]==card
            verify_fit(a,dict(common,code=A.BEFORE))
            draws.add(a["clock"]["draw"])
        assert len(draws)==1
        seedplans.update(draws)
    assert len(seedplans)==len(cards)==8
    for (i,k,b),s in keys():
        v=doc["out"][s]
        verify_out(v,common)
        assert v["slot"]==i and v["model"]==k and v["clock"]==b
        assert v["gpu"][0]==doc["nodes"][i]["gpu"][0]
        assert v["ref"]==doc["done"][i]["cost"]
        expected=None if b=="static"else doc["fits"][f"{k}_{i}"]["weights"]
        assert v["weights"]==expected
    return pin(doc)


def collect(home,code,readings):
    # Re-read completed state on storage, not a planned or cached list.
    assert checksum(home/("src"+code[:10])/"pins.sha256")==code
    assert checksum(home/"external42"/"readings.npy")==readings
    root=home/("job"+code[:10])
    prior=home/("job"+A.BEFORE[:10])
    assert checksum(home/("src"+A.BEFORE[:10])/"pins.sha256")==A.BEFORE
    nodes=[read(prior/f"gpu{i}.json")for i in range(8)]
    done=[read(root/"out"/str(i)/"complete.json")for i in range(8)]
    for i,e in enumerate(done):
        first=read(prior/"out"/str(i)/"complete.json")
        assert first["code"]==A.BEFORE and first["slot"]==i
        for key in ("source","partition","names","plans","n","m"):
            assert first[key]==e[key]
    common=dict(code=code,source=nodes[0]["digest"],records=A.RECORDS,readings=readings)
    src=home/("job"+A.PREVIOUS[:10])/"sources"
    sources={}
    individual={}
    for f in sorted(src.glob("*.json")):
        v=read(f)
        assert v["code"]==A.PREVIOUS
        sources[f.stem]=checksum(f)
        assert set(v["files"]).isdisjoint(individual)
        for path,h in v["files"].items():
            assert ".."not in path and not path.startswith("/")
            assert checksum(src/path)==h
            individual[path]=h
    assert sha(json.dumps(individual,sort_keys=True).encode())==common["source"]
    fits={}
    for f in sorted((prior/"models").glob("*.json")):
        v=read(f)
        assert checksum(f.with_suffix(".pt"))==v["weights"]
        fits[f.stem]=v
    out={}
    assert len(list((root/"out").glob("*/*.npz")))==16*len(A.MODELS)+4
    for j,((i,k,b),s)in enumerate(keys()):
        v=read(root/(s+".json"))
        verify_out(v,common)
        read_forecast(root/(s+".npz"),v)
        out[s]=v
        if j%80==0:print("checked",j,i,k,b,flush=True)
    doc=dict(protocol=A.manifest(),nodes=nodes,done=done,common=common,
             sources=sources,fits=fits,out=out)
    return doc,verify(doc)


def write(home,code,readings,dest):
    doc,h=collect(home,code,readings)
    save(dest,{"gpu.json":encode(doc)})
    print(h,checksum(dest),flush=True)
    return h,checksum(dest)


def save(dest,items):
    with io.BytesIO()as buf:
        with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED)as z:
            for k,v in sorted(items.items()):
                assert ".."not in k and not k.startswith("/")
                z.writestr(zipfile.ZipInfo(k),v,compress_type=zipfile.ZIP_DEFLATED)
        val=buf.getvalue()
        if dest.is_file():assert dest.read_bytes()==val
        else:dest.write_bytes(val)


def unpack(dest,expected,keys):
    assert checksum(dest)==expected
    with zipfile.ZipFile(dest)as z:
        assert sorted(keys)==sorted(z.namelist())and z.testzip()is None
        return {k:z.read(k)for k in keys}
