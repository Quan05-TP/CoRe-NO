"""Build the public replay inputs on the curator, never copy a response."""
import sys,json
from pathlib import Path
from . import protocol as P,holdout,pack,movie
from .ranges import put,sha

def copy(root,dest):
    if root.resolve()==dest.resolve():raise ValueError("separate roots")
    if (dest/"answers").exists() or (dest/"labels").exists() or (dest/"seal.json").exists():
        raise ValueError("closed")
    selected={"query.json":"curator/holdout.json","stress/manifest.json":"stress/manifest.json",
              "temporal/manifest.json":"temporal/manifest.json"}
    for k in ("blind","stress","temporal"):
        for name in ("pilot",*(P.ACQUISITION if k=="blind"else P.PLANS)):
            rel=f"{k}/{name}.npz"
            selected[rel]=rel
    for k,v in selected.items():put(dest/k,(root/v).read_bytes())
    for name in (*P.ACQUISITION,"pilot"):P.design(dest,name)
    for name in (*P.PLANS,"pilot"):
        P.design(dest,name,True)
        movie.data(dest,name,"cpu")
    print("source-free staging complete",len(selected),flush=True)

if __name__=="__main__":
    copy(Path(sys.argv[1]),Path(sys.argv[2]))
