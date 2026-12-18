"""Validate the returned result tables and copy them to the release directory."""
import argparse
from hashlib import sha256
import json
from io import StringIO
import csv
from pathlib import Path
from zipfile import ZipFile

from . import span
from evolve import panel


def check(value,message):
    if not value:
        raise ValueError(message)


def publish(bundle,pin,raw,public,out):
    check(panel.sha(bundle)==pin,"download pin")
    with ZipFile(bundle) as z:
        check(not z.testzip(),"zip")
        data = {n:z.read(n) for n in z.namelist()}
    def get(n):
        return json.loads(data[n])
    def sha(n):
        return sha256(data[n]).hexdigest()
    def save(n,bits):
        dest = out/n
        check(out.resolve() in dest.resolve().parents,n)
        dest.parent.mkdir(parents=True,exist_ok=True)
        if not dest.exists():
            dest.write_bytes(bits)
        check(dest.read_bytes()==bits,"changed "+n)
    seal = get("seal.json")
    score = get("scored.json")
    lock = get("lock.json")
    diag = get("diagnostics.json")
    check(sha("seal.json")==lock["prediction_seal"]==score["seal"]==diag["seal"],"seal")
    check(sha("public.json")==lock["public"] and sha("scored.json")==diag["scored_sha256"],"links")
    check(sha256(Path(__file__).with_name("score.py").read_bytes()).hexdigest()==lock["scoring"],"score code")
    check(set(seal["predictions"])==set(score["scores"])=={k+".npz" for k in lock["timing"]},"inventory")
    check({k+".npz":v for k,v in lock["variance"].items()}==diag["variance_sha256"],"variance")
    check(len(lock["timing"])==864 and len(lock["variance"])==336,"count")
    for name in seal["sources"]:
        check(panel.sha(raw/name)==seal["sources"][name],name)
    for n in data:
        if n.endswith("audit.json") or n=="diagnostics.json":
            a = get(n)
            if n.endswith("audit.json"):
                check(score["scores"]==a["scores"] and a["seal"]==score["seal"],n)
            for k,h in a["outputs"].items():
                check(sha(str(Path(n).with_name(k).as_posix()))==h,k)
        if n.endswith(".csv") or n in ("scored.json","seal.json","diagnostics.json"):
            save(n,data[n])
    rows = list(csv.DictReader(StringIO(data["compute.csv"].decode())))
    check(len(rows)==len({(r["task"],r["arm"],r["seed"]) for r in rows})==480,"weights")
    check(all("A800" in r["device"] and 0<float(r["seconds"])<=12 for r in rows),"budgets")
    receipt = dict(archive=pin,lock=sha("lock.json"),scored=sha("scored.json"),seal=sha("seal.json"),
                   remote_public=sha("public.json"),files={k:sha(k) for k in data if k.endswith(".csv")})
    save("archive.json",(json.dumps(receipt,sort_keys=True,indent=2)+"\n").encode())
    rows = span.run(raw,public,out)
    motion = {r["task"]:r for r in csv.DictReader(StringIO(data["motion.csv"].decode())) if r["arm"]=="Trace"}
    for r in rows:
        if r["method"]=="Trace":
            check(abs(float(motion[r["task"]]["relative_mse"])-r["relative_mse"])<1.e-6,"trace replay")
    print("Verified",len(seal["predictions"]),"records and",len(rows),"span rows")


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("bundle",type=Path)
    p.add_argument("pin")
    for key in ("raw","public","out"):
        p.add_argument(key,type=Path)
    publish(**vars(p.parse_args()))
