"""Reproducible, field-free training and prediction directory."""
import io,zipfile
from hashlib import sha256
from pathlib import Path
from frontier36.package import ROOT
from alias44 import package as base


FILES="""__init__ protocol dual evidence bounded forward deploy""".split()


def build(package,destination,prefix="Forward45"):
    files=base.tree(package,base.EXTRAS)
    rows="".join(sha256(files[k]).hexdigest()+"  "+k+"\n"for k in sorted(files)).encode()
    assert sha256(rows).hexdigest()=="7b23b227eb61c71dffc78bbeb5716700553ff3b96448ff6f5e5062c30f3161c8"
    for name in FILES:
        k="kernel45/"+name+".py"
        files[k]=(ROOT/k).read_bytes().replace(b"\r\n",b"\n")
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
