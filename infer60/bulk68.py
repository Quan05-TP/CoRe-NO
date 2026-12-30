"""Stream larger untouched Cavity files independently of the two range workers.

Use a separate temporary path, and publish by hard link only after signature
verification. Restrict parallelism. Fall back to the range worker by simply
not publishing a partial or missing file.
"""
from pathlib import Path
import sys,time,os
from concurrent.futures import ThreadPoolExecutor
from .vault68 import FOLDER,CAVITY,ZEN,digest
import requests


def transfer(folder,name,endpoint):
    dst=folder/name
    original=folder/(name+".partial")
    tmp=folder/(name+".stream")
    if dst.exists() or original.exists()or tmp.exists():return
    t=time.monotonic()
    with requests.get(endpoint,stream=True,headers={"Accept-Encoding":"identity"},
                      timeout=(15,120))as res:
        if res.status_code in (403,429):
            time.sleep(min(600,max(60,int(res.headers.get("Retry-After","120")))))
            print("hold",name,res.status_code,flush=True)
            return False
        if res.status_code!=200:
            print("bad response",name,res.status_code,flush=True)
            return False
        assert res.url.startswith("https://")
        n=524288128
        with tmp.open("xb")as f:
            for b in res.iter_content(chunk_size=1024**2):
                if original.exists() or dst.exists():break
                assert f.tell()+len(b)<=n
                f.write(b)
            done=f.tell()==n
    if done:
        assert digest(tmp,"md5")==CAVITY[name]
        if not original.exists() and not dst.exists():
            try:os.link(tmp,dst)
            except FileExistsError:assert digest(dst,"md5")==CAVITY[name]
            print("verified",name,round(time.monotonic()-t,1),flush=True)
    tmp.unlink()


def stream(folder,name):
    # Keep a partial from any earlier range or stream worker intact.
    path=folder/(name+".stream")
    if path.exists():return
    for j in range(4):
        try:
            if transfer(folder,name,ZEN+name+"?download=1")is not False:return
        except (requests.RequestException,OSError,ValueError)as exc:
            print("retry",name,j,type(exc).__name__,flush=True)
            if path.exists():return
        time.sleep(30*(j+1))


def run(home):
    d=home/FOLDER/"Cavity"
    assert d.is_dir()
    # The independent range workers start at the opposite end of the list.
    with ThreadPoolExecutor(2)as pool:
        for _ in pool.map(lambda n:stream(d,n),list(CAVITY)[::-1]):pass
    print("stream end",flush=True)


if __name__=="__main__":run(Path(sys.argv[1]))
