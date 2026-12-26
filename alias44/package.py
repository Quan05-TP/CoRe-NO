"""Reproducible, field-free training and prediction directory."""
import io,zipfile
from hashlib import sha256
from pathlib import Path
from frontier36.package import ROOT


BASE="0b8fc5a49755589c4b8cf53324749dc03b0f4e911fab34702dd548ef38f925cf"
FILES="""__init__ exchange roots order_check witness protocol
causal forecast carrier benefit create orbit coherence dispersion transport operator_bank
design ambiguity response""".split()


def tree(package,extras=()):
    path=package/("Forward43"+BASE[:10]+".zip")
    assert sha256(path.read_bytes()).hexdigest()=="fced31b22361050bd490ab0ac483119822102bce9e1fe1643fc8245ca6da7ee3"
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
    for name in FILES+list(extras):
        k="alias44/"+name+".py"
        entries[k]=(ROOT/k).read_bytes().replace(b"\r\n",b"\n")
    return entries


EXTRAS=['records','forward','deploy','seal']


def build(package,destination,prefix="Forward44"):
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
