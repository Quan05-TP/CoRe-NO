"""Recreate the official training split only after verifying the complete archive."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading,re,zipfile,sys,hashlib
import numpy as np
from .registry import ar,save
from . import vessel418 as v,geo419 as g
ROOT="full430a"
LOCK="2bdfaea2e30346aaa6fa1e3c6e689bdf42b382804dc6602859f69bb58145d116"
SHA="758731940e9672b1b0a6a68a5e1fabe3eff499b2bae2d104d958949b53a76ec2"
def source(home):
    f=home/v.src.ROOT/"full423.json"
    assert ar.stamp(f)==LOCK
    item=ar.get(f)
    path=f.parent/item["file"]
    assert item["md"]==v.src.TASK[1][2] and ar.stamp(path)==SHA==item["sha"]
    return path
def run(home):
    root=home/ROOT
    root.mkdir(exist_ok=True)
    src=source(home)
    p=home/v.ROOT/"sealed.json"
    assert ar.stamp(p)==g.LOCK
    seen=ar.get(p)["members"]
    with zipfile.ZipFile(src)as z:
        names=[p for p in z.namelist()if p.endswith(".mat")]
        assert len(names)==3000 and len(set(names))==3000
        store=threading.local()
        def get(i):
            if not hasattr(store,"reader"):store.reader=zipfile.ZipFile(src)
            k=f"Vessel_Data/train/{i}.mat"
            assert store.reader.getinfo(k).file_size<14_000_000
            raw=store.reader.read(k)
            if str(i)in seen:assert hashlib.sha256(raw).hexdigest()==seen[str(i)]
            wave,img=v.read(raw)
            return wave,img
        parts={}
        for tag in ("train","val"):
            ids=[i for i in range(1,2801)if (i%10>0)==(tag=="train")and i!=10]
            with ThreadPoolExecutor(5)as pool:
                wave,img=map(np.stack,zip(*pool.map(get,ids)))
            signature=save(root/f"{tag}.npz",wave=wave,image=img,ids=np.array(ids))
            parts[tag]=dict(n=len(ids),sha=signature)
            hashes=[hashlib.sha256(t.tobytes()).hexdigest()for t in img]
            print(tag,len(ids),len(set(hashes)),np.std(img),np.std(wave),flush=True)
            if tag=="train":ref=set(hashes)
            else:print("identical intersection",len(set(hashes)&ref),flush=True)
    ar.put(root/"sealed.json",dict(source=SHA,prefix=g.LOCK,files=parts))
    print("end",ar.stamp(root/"sealed.json"),flush=True)
if __name__=="__main__":run(Path(sys.argv[1]))
