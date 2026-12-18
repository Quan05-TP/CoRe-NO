"""Verify the published summaries against their seals and historical ledgers."""
import json
import csv
from pathlib import Path
from hashlib import sha256


def read(f):
    with f.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def verify(folder):
    m = json.loads((folder/"audit.json").read_bytes())
    pins = {"sealed.json": m["seal"], **m["outputs"]}
    for name,pin in pins.items():
        b = (folder/name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(b).hexdigest()!=pin:
            raise ValueError(name)
    h = Path(__file__).resolve().parents[1]/"latent"/"results"
    history = read(h/"H3"/"compute.csv")+read(h/"signed"/"signed_compute.csv")
    def key(r, name):
        return (r["task"],r[name],r["seed"])
    fits = read(folder/"compute.csv")
    index = {key(r,"name"):r for r in fits}
    for r in history:
        q = index[key(r,"arm")]
        if any(r[k]!=q[k] for k in ("sha256","steps","best_step","seconds")):
            raise ValueError(key(r,"arm"))
    new = [r for r in fits if r["selected_step"]]
    if (len(index)!=len(fits) or len(fits)!=1200 or len(history)!=552 or len(new)!=648 or
        any(not 0<float(r["seconds"])<=12 for r in fits)):
        raise ValueError("compute ledger")
    t = read(folder/"ids.csv")
    if len(t)!=282 or len({r["raw_sha256"] for r in t})!=282:
        raise ValueError("trajectory collisions")
    print("Verified",len(history),"historical fits,",len(new),"new fits,",len(t),"trajectories")


if __name__=="__main__":
    verify(Path(__file__).parent/"results")
