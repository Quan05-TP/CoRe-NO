"""Fixed transfer extension. Reuse the hash-checked H41 source packet including pilot and training code."""
import io,zipfile
from hashlib import sha256
from pathlib import Path
from frontier36.package import ROOT
from . import experiment as A


FILES="__init__ experiment protocol deploy receipt".split()


def forward(data):
    # Only file locations and code identities change in the inference routine.
    edits=[
        ("from . import deploy as D,stream,pilot,policy",
         "from . import deploy as D\nfrom span41 import stream,pilot,policy"),
        ("from .protocol import","from .experiment import"),
        ("external41","external42"),
        ("root=root)","root=D.previous(root))"),
        ("src=D.path_for(root,key,slot)","src=D.path_for(D.previous(root),key,slot)"),
        ("D.recover(src,code,key","D.recover(src,D.BEFORE,key")]
    s=data.decode()
    for old,new in edits:
        assert s.count(old)==1
        s=s.replace(old,new)
    return s.encode()


def tree(package):
    path=package/("Forward41"+A.BEFORE[:10]+".zip")
    assert sha256(path.read_bytes()).hexdigest()=="3b2755cc8c395aee2668e602d56cdfa52eb3c09f6e67a8ab5fcbd01a81c38405"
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
        k="trial42/"+name+".py"
        entries[k]=(ROOT/k).read_bytes().replace(b"\r\n",b"\n")
    entries["trial42/forward.py"]=forward(entries["span41/forward.py"])
    return entries


def build(package,destination,prefix="Forward42"):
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
