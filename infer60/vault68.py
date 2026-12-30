"""H68 pinned retrieval. Only archive metadata and signatures are logged.

Runs in a private GPFS experiment directory. No parsing of downloaded code,
no credentials. Use the source dataset terms and report the original creators.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,sys,time,os
import requests
from reach53 import archive as ar

FOLDER="reserve68a"
CAVITY={
  "numpy_Bx_0.05_Re_100.npy": "b690eb809274391b44e8fa62539774d0",
  "numpy_Bx_0.05_Re_200.npy": "c7e6daae512d72d2542ed631beaaa732",
  "numpy_Bx_0.05_Re_500.npy": "d0ff48b2cff04dbef347003015332b17",
  "numpy_Bx_0.10_Re_100.npy": "bfbeb8510797091b4ba6d4260768378c",
  "numpy_Bx_0.10_Re_200.npy": "4885db7b259091d1ff430b0cdb81dc08",
  "numpy_Bx_0.10_Re_500.npy": "c3d8a3ed7f7db646eac95962ce3080e5",
  "numpy_Bx_0.15_Re_100.npy": "9f5c4811797241680b7c48054b48315d",
  "numpy_Bx_0.15_Re_200.npy": "bab685ea1e9f4737055a1597cf36157e",
  "numpy_Bx_0.15_Re_500.npy": "edce13121cddd14f552de4c57085b10e",
  "numpy_Bx_0.20_Re_100.npy": "7ff86da049bb09dafb3ff8554554ec87",
  "numpy_Bx_0.20_Re_200.npy": "7b8cdda924e9badbe853c60e09a8ba10",
  "numpy_Bx_0.20_Re_500.npy": "43958add9efded0ec1200e8baba618ba",
  "numpy_Bx_0.25_Re_100.npy": "9e6db903be6d134a034235a17ad6bf22",
  "numpy_Bx_0.25_Re_200.npy": "f672c84a4ce5531baa8d1b554a7786fe",
  "numpy_Bx_0.25_Re_500.npy": "23b2a187d0e057b1d5692267a014ad76",
  "numpy_Bx_0.30_Re_100.npy": "18929926964f5cc1f4094c7f806b51d0",
  "numpy_Bx_0.30_Re_200.npy": "6336479afb228e08377780942fa3a227",
  "numpy_Bx_0.30_Re_500.npy": "d5c66009ade66dbb06dd2fcd87815790",
  "numpy_Bx_0.35_Re_100.npy": "5fd1e2526b3afbdf1c0d3e2af993c26b",
  "numpy_Bx_0.35_Re_200.npy": "db2773851423e2a679b66a6ebab354e4",
  "numpy_Bx_0.35_Re_500.npy": "860594c34637c1fb1eb3d05356c347a5",
  "numpy_Bx_0.40_Re_100.npy": "ed30035a9daf7deb82d490ace8b71b18",
  "numpy_Bx_0.40_Re_200.npy": "658af6a47a2cfd634fae3bfff947457c",
  "numpy_Bx_0.40_Re_500.npy": "784d2041ff0adeb28d696c46e42b018e",
  "numpy_Bx_0.45_Re_100.npy": "b2b168d8a082e0f87764d170a2b49f82",
  "numpy_Bx_0.45_Re_200.npy": "efbe251067c6a4cb77a721f2997c816c",
  "numpy_Bx_0.45_Re_500.npy": "fb7cb26cd7acd643299ea91f88d8464a",
  "numpy_Bx_0.50_Re_100.npy": "3355e6d2da34fe6eaeef1ced13d5dcef",
  "numpy_Bx_0.50_Re_200.npy": "6d78bb76df7a7efd51daabfca88b5b10",
  "numpy_Bx_0.50_Re_500.npy": "7c82bbfde3c6017487501fe7697f76af"
}
PIN={
 "Dispersive":("eirikfagerbakke/zk","42d7551159b0a2f74d1f03d171c14619c0260cec",
   "data/test-00000-of-00001.parquet",319573609,
   "a277dbec0ba41f01687ee81ad3bd42209141de2c69606eeb9cd7b1088120ffda"),
 "Shock":("FluidVerse/2D_SABW_OOOO","58a0448714584e561d25baa2715fe5fadc483e92",
   "256x256/ood_extrapolation_Mas_1.1_2.3_sb_1_2_3_4_5/test.h5",2697802377,
   "546a811a95e415c9d1a22d8c1e9751be63fbb26a24d14e146fce0f80c3560f80")}
BLOCK=8*1024*1024
ZEN="https://zenodo.org/records/19857524/files/"


def read_part(urls,lo,hi,size):
    headers={"Range":f"bytes={lo}-{hi-1}","Accept-Encoding":"identity"}
    for i in range(10):
        try:
            with requests.get(urls[i%len(urls)],stream=True,headers=headers,timeout=(12,90))as r:
                if r.status_code==429:
                    time.sleep(max(35.,float(r.headers.get("Retry-After","65"))))
                    continue
                r.raise_for_status()
                assert r.url.startswith("https://") and r.status_code==206
                assert r.headers["Content-Range"]==f"bytes {lo}-{hi-1}/{size}"
                b=r.raw.read(hi-lo+1)
                assert len(b)==hi-lo
                return b
        except (requests.RequestException,AssertionError,OSError,ValueError,KeyError)as ex:
            print("retry",i,lo,type(ex).__name__,flush=True)
            time.sleep(min(2**i,60))
    raise IOError(f"unavailable range {lo}")


def digest(path,kind="sha256"):
    h=hashlib.new(kind)
    with path.open("rb")as f:
        for b in iter(lambda:f.read(BLOCK),b""):h.update(b)
    return h.hexdigest()


def reserve(root,name,urls,size,known):
    kind="sha256"if len(known)==64 else "md5"
    f=root/name
    part=root/(name+".partial")
    if not f.exists():
        old=part.stat().st_size if part.exists()else 0
        assert old==size or old%BLOCK==0
        with part.open("ab")as fp:
            for lo in range(old,size,BLOCK):
                buf=read_part(urls,lo,min(size,lo+BLOCK),size)
                assert fp.tell()==lo
                fp.write(buf)
                fp.flush()
                if lo%(BLOCK*24)==0:print("progress",name,fp.tell(),size,flush=True)
        if digest(part,kind)!=known:raise ValueError("signature mismatch "+name)
        os.link(part,f)
        part.unlink()
    assert f.stat().st_size==size and digest(f,kind)==known
    h=known if kind=="sha256"else digest(f)
    print("stored",name,size,h,flush=True)
    return dict(file=name,size=size,sha256=h)


def remote(which):
    repo,sha,file,size,sig=PIN[which]
    path="/datasets/"+repo+"/resolve/"+sha+"/"+file
    return which+Path(file).suffix,["https://"+k+path for k in ("hf-mirror.com","huggingface.co")],size,sig


def cases(which):
    if which=="Cavity":
        for name,h in CAVITY.items():yield name,[ZEN+name+"?download=1"],524288128,h
    else:yield remote(which)


def run(home,which):
    root=home/FOLDER/which
    root.mkdir(exist_ok=True,parents=True)
    jobs=list(cases(which))
    with ThreadPoolExecutor(2 if which=="Cavity"else 1)as pool:
        completed=[pool.submit(reserve,root,*a)for a in jobs]
        result=[j.result()for j in completed]
    z=home/FOLDER/(which+".json")
    ar.put(z,result)
    print("manifest",which,len(result),ar.stamp(z),flush=True)
    if which=="Shock":
        import h5py
        with h5py.File(root/result[0]["file"],"r")as data:
            print("keys",list(data)[:5])
            count=[0]
            def show(n,d):
                if count[0]<13 and isinstance(d,h5py.Dataset):
                    print(n,d.shape,d.dtype,d.chunks)
                    count[0]+=1
            data.visititems(show)
    elif which=="Dispersive":
        import pyarrow.parquet as pq
        print("rows",pq.ParquetFile(root/result[0]["file"]).metadata.num_rows)
    else:
        import numpy as np
        print("shape",np.load(root/result[0]["file"],mmap_mode="r",allow_pickle=False).shape)
    print("end",which,flush=True)


if __name__=="__main__":
    assert sys.argv[2] in ("Shock","Dispersive","Cavity")
    run(Path(sys.argv[1]),sys.argv[2])
