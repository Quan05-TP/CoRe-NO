"""Check that all replications use the same model weights and distinct queries."""
import csv
import json
from pathlib import Path
import sys
from hashlib import sha256
from zipfile import ZipFile


def load(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def weights(path,n):
    table = load(path)
    keys = {(a["task"],a["arm"],a["seed"]):a["sha256"] for a in table}
    if len(keys)!=n or len(table)!=n or any(not 0<float(a["seconds"])<=12 for a in table):
        raise ValueError(path)
    return keys


def supplement(bundle,out,original,pin):
    if sha256(bundle.read_bytes()).hexdigest()!=pin:
        raise ValueError(bundle)
    out.mkdir(exist_ok=True,parents=True)
    with ZipFile(bundle) as z:
        if z.testzip():
            raise ValueError("CRC")
        seal = json.loads(z.read("seal.json"))
        scored = json.loads(z.read("scored.json"))
        old = json.loads((original/"seal.json").read_bytes())
        if not (len(seal["predictions"])==936 and set(seal["predictions"])==set(scored["scores"])
                and scored["seal"]==sha256(z.read("seal.json")).hexdigest()
                and old["sources"]==seal["sources"] and all(seal["predictions"][k]==v
                    for k,v in old["predictions"].items())):
            raise ValueError("invalid supplement")
        receipt = dict(seal=scored["seal"],archive=pin,predictions=len(seal["predictions"]),
                       scores=sha256(z.read("scored.json")).hexdigest())
        for n in ("signed.csv","signed_compute.csv","signed_gate.csv","signed_motion.csv"):
            if n in z.namelist():
                (out/n).write_bytes(z.read(n))
        (out/"archive.json").write_bytes((json.dumps(receipt,indent=2)+"\n").encode())


def verify(root):
    seen=set()
    first=weights(root/"H3"/"compute.csv",480)
    for h in ("H3","H4","H5"):
        data=load(root/h/"trajectory_skill.csv")
        ids={(r["task"],r["trajectory"]) for r in data}
        if len(ids)!=192 or ids & seen or first!=weights(root/h/"compute.csv",480):
            raise ValueError(h)
        seen.update(ids)
    if weights(root/"signed"/"signed_compute.csv",72)!=weights(root/"signed5"/"signed_compute.csv",72):
        raise ValueError("signed weight mismatch")
    print(len(seen),"distinct test trajectories and 552 distinct task, model, seed fits verified")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
