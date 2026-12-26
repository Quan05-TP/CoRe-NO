"""Check the full training and prediction inventory before evaluation."""
from pathlib import Path
import numpy as np
from design43 import records as R
from . import geometry as G,forward as F,statistics as Z

CODE="b8412d258050eb1cb4a31230ad982dee223bd363922a95a9b35539e9ee6e9aa7"
PACKETS={"Archive":"3b0bf548677f1a4004c36ebd69fb53ae4569bf15387cb89b65f38ae35eb591ee"}


def verify_clock(m):
    a=m["clock"]
    assert all(a[j]==v for j,v in G.BUDGET.items()if j!="maximum")
    assert a["maximum"]==(524288 if m["code"]==F.FINISH else 262144)
    q=a["quantum"]
    steps=a["history"]
    assert all(t>0. and k==(j+1)*q and (j==0 or t>steps[j-1][1])for j,(k,t)in enumerate(steps))
    assert a["fixed"]<=steps[-1][0]<=a["maximum"]and steps[-1][1]>a["limit"]
    assert a["used"]==dict(time=[e for e in steps if e[1]<=a["limit"]][-1],
                            fixed=steps[a["fixed"]//q-1])
    assert a["seed"]==G.SEEDS[m["slot"]]and a["average"] and m["peak"]>0
    assert [v[0]for v in m["checks"]]==list(G.CLOCKS)
    assert max(v[-1]for v in m["checks"])<.001
    assert np.isfinite(a["final_loss"])
    return dict({k:v for k,v in a.items()if k!="history"},historyHash=R.pin(steps),last=steps[-1])


def sources(home):
    heads={}
    for code in (F.BASE,F.FINISH,F.MAIN,CODE):
        folder=home/("src"+code[:10])
        pin=folder/"pins.sha256"
        assert R.checksum(pin)==code
        d=dict()
        for line in pin.read_text().splitlines():
            sha,k=line.split("  ")
            assert R.checksum(folder/k)==sha
            d[k]=sha
        heads[code]=d
    for code,other in heads.items():
        assert all(heads[CODE][k]==v for k,v in other.items())
    bank=F.root(home,F.BASE)/"shared"
    m={k:R.read(bank/(k+".json"))for k in G.LAYOUTS}
    for k,h in m.items():
        assert h["bank"]==R.checksum(bank/(k+".npy"))and h["layout"]==k
    assert len({h["target"]for h in m.values()})==1
    return m


def training(home):
    inputs=sources(home)
    fits={}
    devices=[]
    failures=[]
    for i in range(8):
        full=R.read(F.root(home,F.MAIN)/f"complete{i}.json")
        patch=R.read(F.root(home,F.FINISH)/f"complete{i}.json")
        for head,code in ((full,F.MAIN),(patch,F.FINISH)):
            assert head["inputs"]==inputs and head["code"]==code and head["slot"]==i
        assert full["draw"]==patch["draw"]
        assert full["models"]==list(map(list,F.Q.order(i)))
        assert all(k in G.BASIC and p in G.LAYOUTS for k,p in patch["models"])
        log=(home/f"base46{i}.log").read_text()
        assert len(patch["models"])==log.count("RuntimeError: incomplete budget")
        failures.append(patch["models"])
        gpu=set()
        for k in F.LEARNED:
            for p in G.LAYOUTS:
                h,path=F.locate(home,k,p,i)
                assert h["code"]==(F.FINISH if [k,p]in patch["models"]else
                                   F.BASE if k in G.BASIC else F.MAIN)
                assert "A800"in h["gpu"][1]and h["clock"]["draw"]==full["draw"]
                assert h["source"]==inputs[p]["bank"]
                gpu.add(h["gpu"][0])
                fits[path.stem]=dict(h,clock=verify_clock(h))
        assert len(gpu)==1
        devices.append(gpu.pop())
    assert len(set(devices))==8 and len(fits)==240
    return dict(inputs=inputs,fits=fits,devices=devices,reruns=failures)


def inventory(home,key):
    for p in G.LAYOUTS:
        for k in (F.CPU,)+F.N.TYPES:
            j=-1 if k==F.CPU else (F.N.TYPES.index(k)*3+G.LAYOUTS.index(p))%8
            yield p,k,j,"static",F.area(home,CODE,key,j,p,k,"static")
        for j in range(8):
            for k in F.LEARNED:
                for c in G.CLOCKS:
                    yield p,k,j,c,F.area(home,CODE,key,j,p,k,c)


def commit(home,key):
    t=training(home)
    x,d=F.read(home,key)
    src=F.root(home,CODE)/key
    for i,h in enumerate(t["devices"]):
        assert R.read(src/str(i)/"complete.json")==dict(d,slot=i,code=CODE,device=h)
    files={}
    for p,k,j,c,f in inventory(home,key):
        a=R.read(f.with_suffix(".json"))
        assert all(a[m]==v for m,v in d.items())
        assert (a["code"],a["layout"],a["method"],a["slot"],a["clock"])==(CODE,p,k,j,c)
        assert a["seconds"]>0. and R.digest(a["file"])==R.checksum(f.with_suffix(".zip"))
        if c!="static":assert a["weights"]==t["fits"][p+"_"+k+"_"+str(j)]["weights"]
        elif k!=F.CPU:assert a["source"]==t["inputs"][p]["bank"]and len(a["fit"])==3
        files[f.relative_to(src).as_posix()]=a
    assert len(files)==len(list(src.glob("*/*/*.zip")))==len(list(src.glob("*/*/*.json")))==495
    out=dict(archive=d,training=t,files=files,code=CODE)
    R.put(src/"receipt.json",R.encode(out))
    print("committed",key,len(files),R.pin(out),flush=True)
    return out


def score(home,key):
    record=commit(home,key)
    src=F.root(home,CODE)/key
    assert record==R.read(src/"receipt.json")
    if key=="Archive":label=PACKETS[key];fields={}
    else:
        fields=R.read(home/(key+"Fields.json"))
        label=fields["labels"]
    d=F.C.load(home/(key+"Labels.zip"),label)
    assert set(d)=={"y","meta"}and np.isfinite(d["y"]).all()
    t=Z.Tabulate(key,d["meta"],d["y"])
    raw=t.y
    assert raw.shape==(F.COUNTS[key],16)
    for p,k,j,c,path in inventory(home,key):
        v,a=F.recover(path,k,len(raw))
        assert a==record["files"][path.relative_to(src).as_posix()]
        names=F.SIMPLE if k==F.CPU else ((k,)+F.T.EXTRA if k==F.PROPOSAL else (k,))
        t.add(p,None if c=="static"else (c,j),names,v)
    z=t.finish()
    file=home/("Summary46"+key+".zip")
    stats={k:R.sha(v.tobytes())for k,v in z.items()}
    h=R.encode(dict(record=record,commitment=R.pin(record),target=label,index=t.index,fields=fields,
                    hashes=stats,methods=list(F.ALL),layouts=list(G.LAYOUTS)))
    digest=F.C.pack(file,dict(z,header=np.frombuffer(h,np.uint8)))
    print("scored",key,digest,file.stat().st_size,flush=True)
    return digest


def receive(path,sha):
    d=F.C.load(path,sha)
    import json
    h=json.loads(d.pop("header").tobytes())
    assert h["methods"]==list(F.ALL)and h["layouts"]==list(G.LAYOUTS)
    r=h["record"]
    assert h["commitment"]==R.pin(r)and r["code"]==CODE
    key=r["archive"]["archive"]
    if key=="Archive":
        assert h["target"]==PACKETS[key]and r["archive"]["inputs"]==F.ARCHIVE
    else:
        assert h["target"]==h["fields"]["labels"]and r["archive"]["inputs"]==h["fields"]["inputs"]
    assert len(r["training"]["fits"])==240 and len(set(r["training"]["devices"]))==8
    assert len(r["files"])==495
    assert h["hashes"]=={k:R.sha(v.tobytes())for k,v in d.items()}
    Z.validate(key,h["index"],d)
    return h,d


if __name__=="__main__":
    import sys
    F.D.pinned(sys.argv[2])
    for k in sys.argv[3:]:score(Path(sys.argv[1]).resolve(),k)
