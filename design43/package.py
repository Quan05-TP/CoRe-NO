"""Reproducible, field-free training and prediction directory."""
import io,zipfile
from hashlib import sha256
from pathlib import Path
from frontier36.package import ROOT,take


BASE="496096568fbc5fcddb23caf0f08e842412df971e6643f885d19a98fce6e28f14"
FILES="""__init__ laboratory waves transport aperture response feedback reference
    innovation pilot blocks arrangement prolong clock diversity designs channel
    choice screen junction paths continuum controls protocol""".split()


def tree(package,extras=()):
    path=package/("Forward41"+BASE[:10]+".zip")
    assert sha256(path.read_bytes()).hexdigest()=="3b2755cc8c395aee2668e602d56cdfa52eb3c09f6e67a8ab5fcbd01a81c38405"
    entries={}
    with zipfile.ZipFile(path)as z:
        pins=z.read("pins.sha256")
        assert sha256(pins).hexdigest()==BASE
        for s in pins.decode().splitlines():
            h,k=s.split("  ")
            assert ".."not in k and not k.startswith("/")and k not in entries
            b=z.read(k)
            assert sha256(b).hexdigest()==h
            entries[k]=b
    # Only the placement geometry is needed from the old Jacobian study.
    entries["span41/ambiguity.py"]=(
        "import numpy as np,torch,math\nfrom frontier36 import risk\n"+
        take("span41/ambiguity","make")).encode()
    entries["span41/readouts.py"]=(
        "import torch\nfrom . import ambiguity as M\n"+
        take("span41/readouts","locations")).encode()
    entries["span41/design.py"]=(
        "REGIMES="+(ROOT/"span41/design.py").read_text("utf8").split("REGIMES=")[1].split("SEEDS=")[0]).encode()
    entries["span41/selection.py"]=(
        "from dataclasses import dataclass\nimport numpy as np\nK=8\n"+
        take("span41/selection","Instrument")).encode()
    for name in FILES+list(extras):
        k="design43/"+name+".py"
        entries[k]=(ROOT/k).read_bytes().replace(b"\r\n",b"\n")
    return entries


EXTRAS=['records','forward','deploy','seal']


def build(package,destination,prefix="Forward43"):
    files=tree(package,EXTRAS)
    for k,b in files.items():
        if k.endswith(".py"):compile(b,k,"exec")
    pins="".join(sha256(files[k]).hexdigest()+"  "+k+"\n"for k in sorted(files)).encode()
    digit=sha256(pins).hexdigest()
    files["pins.sha256"]=pins
    destination.mkdir(parents=True,exist_ok=True)
    path=destination/(prefix+digit[:10]+".zip")
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED)as z:
        for k,b in sorted(files.items()):
            info=zipfile.ZipInfo(k)
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,b)
    data=buf.getvalue()
    if path.exists():assert path.read_bytes()==data
    else:path.write_bytes(data)
    print(path.name,digit,sha256(data).hexdigest(),len(files),len(data),flush=True)
    return path,digit


if __name__=="__main__":
    import sys
    build(Path(sys.argv[1]),Path(sys.argv[2]))
