"""Layer the new prediction code onto the exact H38 runtime.

The old package can be reproduced locally by pulse38.package.
No target, historical development record or fitted state is included.
"""
import io,zipfile
from hashlib import sha256
from pathlib import Path
from frontier36.package import take,ROOT
from . import protocol as A


FILES="""__init__ axes reader order packet rays pedestal slowfit policy shared stream fronts rolls
         protocol deploy forward receipt""".split()


def tree(package):
    path=package/("Forward38"+A.BEFORE[:10]+".zip")
    assert sha256(path.read_bytes()).hexdigest()=="766fbd3d9c233c7f0dec534f8334465ea9f7f297939798648920ee764af6ccf6"
    entries={}
    with zipfile.ZipFile(path)as z:
        pins=z.read("pins.sha256")
        assert sha256(pins).hexdigest()==A.BEFORE
        for s in pins.decode().splitlines():
            h,k=s.split("  ")
            assert ".."not in k and not k.startswith("/")and k not in entries
            b=z.read(k)
            assert sha256(b).hexdigest()==h
            entries[k]=b
    for name in FILES:
        k="span41/"+name+".py"
        entries[k]=(ROOT/k).read_bytes().replace(b"\r\n",b"\n")
    entries["span41/pilot.py"]=(
        "from pulse38 import pilot\nfrom escape30 import budget\n\n\n"+
        take("span41/pilot","create","fit")).encode()
    # Use only the Galerkin basis and operators. No dataset reader,
    # path, initial-condition file, network fetch or test integrator.
    channel=take("pulse38/boussinesq","bases","basis","dot","Channel")
    channel=channel.split("    def initialize(")[0].rstrip()+"\n"
    entries["pulse38/boussinesq.py"]=(
        "import numpy as np\nfrom numpy.polynomial import chebyshev as C\n"+
        "from numpy.polynomial.legendre import leggauss\n"+
        "from scipy.linalg import solve_triangular\nPR=.7\nREF=64,96\n\n\n"+
        channel).encode()
    return entries


def build(package,destination,prefix="Forward41"):
    files=tree(package)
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
