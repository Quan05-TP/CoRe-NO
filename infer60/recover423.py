"""A contiguous prefix and HTTP suffix can be checked against the publisher MD5."""
from pathlib import Path
import requests,os,hashlib,time,sys,zipfile,shutil
from .data407 import ROOT,TASK,PART
from .vault68 import digest
from .registry import ar
ENDHASH="9187597375c2d82317678563271d51a63756cf562cc38d8739af12439bf73d89"
def run(home):
    p=home/ROOT
    name,n,md=TASK[1]
    url=f"https://zenodo.org/records/10719987/files/{name}.zip"
    stop=PART*115
    out=p/"suffix423.bin"
    final=p/"Vessel_verified423.zip"
    if final.exists():
        assert digest(final,"md5")==md
        print("verified",digest(final),flush=True)
        return
    h=p/"central.bin"
    assert digest(h)==ENDHASH
    for j in range(115):assert(p/f"Vessel_Data_piece{j*PART}").stat().st_size==PART
    for trial in range(6):
        done=out.stat().st_size if out.exists()else 0
        start=stop+done
        if start==n:break
        assert start<n
        try:
            with requests.get(url,headers={"Range":f"bytes=-{n-start}","Accept-Encoding":"identity"},timeout=(12,100),stream=True)as r:
                print("retrieval",trial,r.status_code,r.headers.get("Content-Range"),flush=True)
                if r.status_code==429:
                    time.sleep(max(90.,float(r.headers.get("Retry-After","120"))))
                    continue
                r.raise_for_status()
                assert r.status_code==206 and r.url.startswith("https://")
                assert r.headers["Content-Range"]==f"bytes {start}-{n-1}/{n}"
                with out.open("ab")as f:
                    assert f.tell()==done
                    for i,g in enumerate(r.iter_content(chunk_size=4*1024*1024)):
                        assert f.tell()+stop+len(g)<=n
                        f.write(g)
                        if i%16==0:print("bytes",stop+f.tell(),n,flush=True)
        except (requests.RequestException,OSError,AssertionError)as exc:
            print("retry",trial,type(exc).__name__,flush=True)
            time.sleep(min(45*2**trial,240))
    assert out.stat().st_size+stop==n
    with out.open("rb")as f:
        f.seek(-1600000,2)
        assert hashlib.sha256(f.read()).hexdigest()==ENDHASH
    tmp=p/"verified423.building"
    with tmp.open("xb")as dest:
        for j in range(115):
            with(p/f"Vessel_Data_piece{j*PART}").open("rb")as inp:shutil.copyfileobj(inp,dest,4*1024**2)
        with out.open("rb")as inp:shutil.copyfileobj(inp,dest,4*1024**2)
    assert tmp.stat().st_size==n and digest(tmp,"md5")==md
    with zipfile.ZipFile(tmp)as z:assert len(z.infolist())==3003
    os.rename(tmp,final)
    f=p/"full423.json"
    ar.put(f,dict(file=final.name,size=n,md=md,sha=digest(final)))
    print("verified",ar.stamp(f),ar.get(f)["sha"],flush=True)
if __name__=="__main__":run(Path(sys.argv[1]))
