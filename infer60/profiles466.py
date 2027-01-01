"""Pinned numeric-only SNIST releases on cluster. No official test file in development."""
from pathlib import Path
import io,sys,hashlib,urllib.request,time
import numpy as np
from .registry import ar
from .report69 import archive
ROOT="profiles466a"
REV="a9fadf4a4ff1d0570cf02ed09116e025348f4a0f"
SOURCE="https://raw.githubusercontent.com/LukasMosser/SNIST/"+REV+"/data/"
CATALOG={
    "train_amplitudes":(13008128,"f9127132af74ac80af0a93782f253782043caff6"),
    "train_velocities":(21728,"202b5501f41e3981601bf8f1058054a95c4a39ce"),
    "test_amplitudes":(3252128,"7d9bcd0b3f39b89fb9e03528f6eed800540fbc0f"),
    "test_amplitudes_noise_1":(3252128,"d06f7a91818bcaaafeecafffad70b130bed1c18a"),
    "test_amplitudes_noise_2":(3252128,"a84d1274924bda8523603a99d59938975e5336b0"),
    "test_velocities":(5528,"d674049be2fedff73de79547cbbcd51153d4aabc")}
def verify(data,tag):
    n,sha=CATALOG[tag]
    assert len(data)==n
    assert hashlib.sha1(("blob %d"%n).encode()+b"\x00"+data).hexdigest()==sha
def read(home,tag,fetch=False):
    root=home/ROOT
    p=root/(tag+".npy")
    if not p.exists()and fetch:
        t=time.monotonic()
        n=CATALOG[tag][0]
        url="https://api.github.com/repos/LukasMosser/SNIST/git/blobs/"+CATALOG[tag][1]
        req=urllib.request.Request(url,headers={"Accept":"application/vnd.github.raw+json"})
        for i in range(4):
            try:
                with urllib.request.urlopen(req,timeout=27)as r:
                    assert r.geturl()==url and r.status==200
                    data=r.read(n+1)
                verify(data,tag)
                with p.open("xb")as w:w.write(data)
                print("received",tag,n,round(time.monotonic()-t,2),flush=True)
                break
            except (OSError,AssertionError)as exc:
                print("retry",tag,i,type(exc).__name__,flush=True)
                if i==3:raise
                time.sleep(2**i)
    data=p.read_bytes()
    verify(data,tag)
    a=np.load(io.BytesIO(data),allow_pickle=False).squeeze()
    assert a.dtype==np.float32 and np.isfinite(a).all()
    n=600 if tag.startswith("train") else 150
    if a.shape==(n,20,271):a=a.transpose(0,2,1)
    assert a.shape==((n,271,20)if "amplitudes"in tag else (n,9)),a.shape
    return np.ascontiguousarray(a)
def study(home):
    root=home/ROOT
    root.mkdir(exist_ok=True)
    tags=list(CATALOG)[:2]
    x,y=[read(home,k,True)for k in tags]
    idx=np.arange(600)%6!=5
    def hashes(a):return {hashlib.sha256(row.tobytes()).digest()for row in a}
    stats={}
    for a,tag in zip((x,y),tags):
        b=a[idx]
        d=dict(size=list(a.shape),unique=len(hashes(b)),intersect=len(hashes(b)&hashes(a[~idx])),
            minimum=float(b.min()),maximum=float(b.max()),mean=float(b.mean()),std=float(b.std()),
            centered=float(b.std(0).mean()),rms_centered=float(np.sqrt(np.mean(b.var(0)))))
        stats[tag]=d
        print(tag,d,flush=True)
    print("profiles",np.round(y[idx].mean(0),2),np.round(y[idx].std(0),2))
    print("time",np.round(np.array([np.mean(np.var(b,0))**.5 for b in np.array_split(x[idx],14,axis=1)]),5))
    print("receivers",np.round(np.mean(np.var(x[idx],0),axis=0)**.5,5))
    ar.put(root/"sealed.json",dict(source=REV,statistics=stats,checksums={k:ar.stamp(root/(k+".npy"))for k in tags}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json"],"pack466_")
if __name__=="__main__":study(Path(sys.argv[1]))
