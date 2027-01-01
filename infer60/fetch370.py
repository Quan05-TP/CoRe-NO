"""Pinned thermal calibration and sealed references. Do not parse solution arrays here."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,json,sys,time,hashlib
import requests
from .registry import ar,table
from .report69 import archive
ROOT="fetch370a"
REPO="ricardofitas/sparse-sensor-thermal-inference"
REV="e014d769fa3237fe4f5827578ec32ec0e8818924"
NAMES=("protocol.json","data/historical_forcing.csv","data/calibration.jsonl","data/reference_fields.npz",
       "data/fit_parameters.csv","data/evaluation_metrics.csv","provenance/sha256sums.txt")
def get(p):
    for i in range(4):
        host="hf-mirror.com"if i!=2 else "huggingface.co"
        path=f"datasets/{REPO}/resolve/{REV}/{p}" if p else f"api/datasets/{REPO}/revision/{REV}?blobs=true"
        try:
            r=requests.get("https://"+host+"/"+path,timeout=(9,28))
            r.raise_for_status()
            return r.content
        except Exception as e:print("retry",p,type(e).__name__,flush=True)
    raise RuntimeError(p)
def main(root,home):
    db=json.loads(get(""))
    assert db["sha"]==REV
    index={r["rfilename"]:r for r in db["siblings"]}
    def task(p):
        name=p.split("/")[-1]
        if p in NAMES[2:6]:
            f=root/"restricted"/name
        else:f=root/name
        d=f.read_bytes()if f.is_file()else get(p)
        e=index[p]
        assert e["size"]==len(d)
        sha=ar.sha(d)
        if e.get("lfs"):assert sha==e["lfs"]["sha256"]
        else:
            mark=("blob "+str(len(d))).encode()+bytes([0])
            assert hashlib.sha1(mark+d).hexdigest()==e["blobId"]
        if not f.exists():ar.write(f,d)
        print(name,len(d),flush=True)
        return dict(path=p,file=str(f.relative_to(root)),sha=sha,size=len(d))
    (root/"restricted").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=5)as pool:
        jobs=list(pool.map(task,NAMES))
    lines=(root/"sha256sums.txt").read_text().splitlines()
    sums={r.split()[-1].strip("*"):r.split()[0]for r in lines if len(r.split())>=2}
    for task in jobs[:-1]:
        path=task["path"]
        matching=[v for k,v in sums.items()if k.endswith(path)]
        assert matching==[task["sha"]],(path,matching,list(sums))
    with (root/"historical_forcing.csv").open(encoding="utf-8-sig")as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==388
    print("forcing",list(rows[0]),flush=True)
    print("schema",list(json.loads((root/"restricted"/"calibration.jsonl").open().readline())),flush=True)
    table(root/"files.csv",jobs)
    ar.put(root/"sealed.json",dict(commit=REV,source=REPO,files=jobs,hours=len(rows),columns=list(rows[0])))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["files.csv","sealed.json"],"pack370_")
if __name__=="__main__":
    root=Path(sys.argv[1])
    assert root.name==ROOT
    main(root,Path("."))
