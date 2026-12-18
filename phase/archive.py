"""Verify and publish the small returned tables without raw frames or weights."""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
from zipfile import ZipFile


def digest(b):
    return sha256(b).hexdigest()


def check(flag,message):
    if not flag:
        raise ValueError(message)


def publish(archives,work,out):
    data,hashes={},{}
    for suffix in ("transfer","confirm","matched","diagnostics","cost"):
        path=archives/("phase_"+suffix+".zip")
        hashes[path.name]=digest(path.read_bytes())
        with ZipFile(path) as z:
            check(not z.testzip(),path.name)
            for name in z.namelist():
                check(name not in data,name)
                data[name]=z.read(name)
    out.mkdir(exist_ok=True,parents=True)
    def save(name,b):
        dest=out/name
        check(out.resolve() in dest.resolve().parents,name)
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():
            check(dest.read_bytes()==b,"changed "+name)
        else:
            dest.write_bytes(b)
    def get(n):
        return json.loads(data[n])
    seals={}
    for name,blob in data.items():
        if name.endswith("/seal.json"):
            base=name.rsplit("/",1)[0]
            info=get(name)
            signature=digest(blob)
            seals[base]=dict(count=len(info["predictions"]),sha256=signature)
            if base+"/scored.json" in data:
                scores=get(base+"/scored.json")
                check(set(scores["scores"])==set(info["predictions"]) and scores["seal"]==signature,base)
        if name.endswith("/audit.json"):
            info=get(name)
            base=name.split("/report/")[0]
            check(info["scores"]==get(base+"/scored.json")["scores"],name)
            check(info["seal"]==digest(data[base+"/seal.json"]),name)
            for file,pin in info["outputs"].items():
                check(digest(data[name[:-10]+file])==pin,name)
        if name.endswith(".csv"):
            check(b"Users\\" not in blob and b"/root/" not in blob,name)
            path=name.replace("phase_results/","H1/").replace("second_result/","H2/")
            save(path,blob.replace(b"\r\n",b"\n"))
    for key,pin in get("phase_results/matrix.json").items():
        check(seals["phase_results/"+key]["sha256"]==pin,key)
    ledger=io.StringIO()
    w=csv.writer(ledger,lineterminator="\n")
    w.writerow(["holdout","task","trajectory"])
    for t in ("Acoustic","CFD","RB"):
        used=set()
        for i,folder in enumerate(("evo_raw","phase_raw","phase_second")):
            m=json.loads((work/folder/(t+".source.json")).read_bytes())
            ids=set(m["splits"]["test"]["ranges"])
            check(len(ids)==64 and not used.intersection(ids),t)
            used.update(ids)
            if i:
                w.writerows((f"H{i}",t,g) for g in sorted(ids))
                for split in ("train","val"):
                    file=f"{t}.{split}.npz"
                    check((work/folder/file).read_bytes()==(work/"evo_raw"/file).read_bytes(),file)
    save("ids.csv",ledger.getvalue().encode())
    rows=[]
    for key in sorted(data):
        if key.startswith("phase_frozen/") and key.endswith(".json"):
            r=get(key)
            check("A800" in r["device"] and r["batch"]==64 and len(r["validation"])==8,key)
            check(0<r["seconds"]<=8 and r["cap_seconds"]==8,key)
            rows.append([key.split("/")[1].split(".")[0]]+[r[x] for x in
                         ("arm","seed","steps","seconds","attempted_seconds","best_step","params","sha256")])
    check(len(rows)==168,"training matrix")
    table=io.StringIO()
    w=csv.writer(table,lineterminator="\n")
    w.writerow(["task","arm","seed","steps","seconds","attempted_seconds","best_step","parameters","weight_sha256"])
    w.writerows(rows)
    save("H2/compute.csv",table.getvalue().encode())
    save("archives.json",(json.dumps(dict(files=hashes,seals=seals),indent=2,sort_keys=True)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for n in ("archives","work","out"):
        p.add_argument(n,type=Path)
    publish(**vars(p.parse_args()))
