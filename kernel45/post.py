"""Minimal offline package for score reduction on the shared CPU node."""
from pathlib import Path
from design43 import records as R
from . import reduce as E


def build(folder):
    home=Path(__file__).resolve().parents[1]
    files={}
    parts=("__init__","protocol","records","scoring","custody","seal")
    for key,names in {"alias44":parts,"design43":parts,
                      "kernel45":("__init__","protocol","verify","reduce")}.items():
        for name in names:
            f=key+"/"+name+".py"
            raw=(home/f).read_bytes().replace(b"\r\n",b"\n")
            compile(raw,f,"exec")
            files[f]=raw
    rows="".join(R.sha(files[k])+"  "+k+"\n"for k in sorted(files))
    files["pins.sha256"]=rows.encode()
    sha=R.sha(rows.encode())
    path=folder/("Readout45"+sha[:10]+".zip")
    R.save(path,files)
    return dict(file=path.name,pin=sha,sha=R.checksum(path),
                schema=R.pin([E.schema(g)for g in E.SETS]))
