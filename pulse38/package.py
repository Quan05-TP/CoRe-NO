"""Layer the new prediction code onto the exact H36 runtime.

The old package can be reproduced locally by frontier36.package.
No target, historical development record or fitted state is included.
"""
import io,zipfile
from hashlib import sha256
from pathlib import Path
from frontier36.package import take,ROOT
from . import protocol as A


FILES="""__init__ arch cone window families echoes paths witness admissible
         stream protocol deploy forward receipt""".split()


def tree(package):
    path=package/("Forward36"+A.PREVIOUS[:10]+".zip")
    assert sha256(path.read_bytes()).hexdigest()=="d946f311b1564c1b52666d6e2304d94b75821d023f283123d3b081cd5d3bbb36"
    entries={}
    with zipfile.ZipFile(path)as z:
        pins=z.read("pins.sha256")
        assert sha256(pins).hexdigest()==A.PREVIOUS
        for s in pins.decode().splitlines():
            h,k=s.split("  ")
            assert ".."not in k and not k.startswith("/")and k not in entries
            b=z.read(k)
            assert sha256(b).hexdigest()==h
            entries[k]=b
    for name in FILES:
        k="pulse38/"+name+".py"
        entries[k]=(ROOT/k).read_bytes().replace(b"\r\n",b"\n")
    entries["pulse38/pilot.py"]=(
        "from relay35 import study\nfrom escape30 import budget\nfrom resolve31 import learn\n\n\n"+
        take("pulse38/pilot","create","fit")).encode()
    return entries


def build(package,destination,prefix="Forward38"):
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
