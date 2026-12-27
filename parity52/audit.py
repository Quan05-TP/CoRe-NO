"""Check the full training and prediction inventory before evaluation."""
from pathlib import Path
import numpy as np
from design43 import records as R
from . import runner as U,forward as F,statistics as Z
G=U.G

CODE="3faefd45390e38be728488effba73332ee8d1a345ac8941df5e236633b8c43f3"
PACKETS={"Archive":"3b0bf548677f1a4004c36ebd69fb53ae4569bf15387cb89b65f38ae35eb591ee"}


from interior50 import audit as H
verify_clock=H.verify_clock


def training(home):
    old=H.training(home)
    assert H.CODE=="988938763233a0529c1fe10615f67e28210497be71d545412f6970369f6815d8"
    latest=home/("src"+CODE[:10])
    for code in (F.EXPERIMENT,CODE):
        p=home/("src"+code[:10])
        pin=p/"pins.sha256"
        assert R.checksum(pin)==code
        for line in pin.read_text().splitlines():
            sha,k=line.split("  ")
            assert R.checksum(p/k)==R.checksum(latest/k)==sha
    fits=old["fits"]
    for slot in range(8):
        ctrl=R.read(F.root(home,F.EXPERIMENT)/f"complete{slot}.json")
        base=R.read(F.root(home,F.BASE)/f"complete{slot}.json")
        assert ctrl["inputs"]==old["inputs"] and ctrl["slot"]==slot
        assert ctrl["draw"]==base["draw"] and ctrl["code"]==F.EXPERIMENT
        assert ctrl["models"]==list(map(list,U.order(slot,F.K.ALL)))
        for k in F.K.ALL:
            a,path=F.locate(home,k,U.PRIMARY,slot)
            assert a["clock"]["draw"]==base["draw"]
            assert a["gpu"][0]==old["devices"][slot]
            assert a["code"]==F.EXPERIMENT and path.stem not in fits
            fits[path.stem]=dict(a,clock=verify_clock(a))
    assert len(fits)==288
    return old


def inventory(home,key):
    for p in U.LAYOUTS:
        for k in (F.CPU,)+F.N.TYPES:
            j=-1 if k==F.CPU else (F.N.TYPES.index(k)*len(U.LAYOUTS)+U.LAYOUTS.index(p))%8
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
        if c!="static":assert np.isfinite(a["forward1024"])and a["forward1024"]>0 and a["weights"]==t["fits"][p+"_"+k+"_"+str(j)]["weights"]
        elif k!=F.CPU:assert a["source"]==t["inputs"][p]["bank"]and len(a["fit"])==3
        files[f.relative_to(src).as_posix()]=a
    assert len(files)==len(list(src.glob("*/*/*.zip")))==len(list(src.glob("*/*/*.json")))==581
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
        names=F.SIMPLE if k==F.CPU else ((k,)+F.EXTRA if k==F.PROPOSAL else (k,))
        t.add(p,None if c=="static"else (c,j),names,v)
    z=t.finish()
    file=home/("Summary52"+key+".zip")
    stats={k:R.sha(v.tobytes())for k,v in z.items()}
    h=R.encode(dict(record=record,commitment=R.pin(record),target=label,index=t.index,fields=fields,
                    hashes=stats,methods=list(F.ALL),layouts=list(U.LAYOUTS)))
    digest=F.C.pack(file,dict(z,header=np.frombuffer(h,np.uint8)))
    print("scored",key,digest,file.stat().st_size,flush=True)
    return digest


def receive(path,sha):
    d=F.C.load(path,sha)
    import json
    h=json.loads(d.pop("header").tobytes())
    assert h["methods"]==list(F.ALL)and h["layouts"]==list(U.LAYOUTS)
    r=h["record"]
    assert h["commitment"]==R.pin(r)and r["code"]==CODE
    key=r["archive"]["archive"]
    if key=="Archive":
        assert h["target"]==PACKETS[key]and r["archive"]["inputs"]==F.ARCHIVE
    else:
        assert h["target"]==h["fields"]["labels"]and r["archive"]["inputs"]==h["fields"]["inputs"]
    assert len(r["training"]["fits"])==288 and len(set(r["training"]["devices"]))==8
    assert len(r["files"])==581
    assert h["hashes"]=={k:R.sha(v.tobytes())for k,v in d.items()}
    Z.validate(key,h["index"],d)
    return h,d


if __name__=="__main__":
    import sys
    U.pinned(Path(sys.argv[1]).resolve(),sys.argv[2])
    for k in sys.argv[3:]:score(Path(sys.argv[1]).resolve(),k)
