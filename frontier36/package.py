"""Build a self-contained CUDA tree from reviewed code in the repository.

The embedded H26 and H31 packages contain library code only. Prune
unneeded curator and optional fitting imports. No reports, trajectories,
answer keys or fitted model parameters are placed in the runtime.
"""
from pathlib import Path
from hashlib import sha256
import ast,io,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
LEGACY=("Front26930181fe38.zip","Resolve318fea60923a.zip")
DIGESTS=("930181fe381282fbbfedd16a8d35df4248fe17e3514ea6a40faf4df029ddc5f1",
         "8fea60923a7084f4c6ef57198f06fd911282459b91a0e65bd3da78bb7bf21505")
SAME={
"aperture32":"nonlinear sources shot",
"reach33":"innovation widths",
"relay34":"continuation geometry packets",
"relay35":"chain jets dispersion gauge losses shell robust path martingale cells acoustic regimes",
"resolve31":"clock_test sensor_pairs",
"frontier36":"__init__ pressure prepare shear bridge branch arrival aperture risk chart flight exchange margin catalog stream deploy decision trust forward parallel protocol receipt",
}


def take(rel,*names):
    data=(ROOT/(rel+".py")).read_text(encoding="utf8")
    keys={n.name:n for n in ast.parse(data).body if isinstance(n,(ast.ClassDef,ast.FunctionDef))}
    def source(name):
        n=keys[name]
        first=min([n.lineno]+[i.lineno for i in n.decorator_list])
        return "\n".join(data.splitlines()[first-1:n.end_lineno])
    return "\n\n\n".join(source(k)for k in names)+"\n"


def additions():
    for pkg,names in SAME.items():
        if pkg not in ("resolve31","frontier36"):yield pkg+"/__init__.py",""
        for key in names.split():
            k=pkg+"/"+key+".py"
            yield k,(ROOT/k).read_text("utf8")
    for k in ("relay34/material","aperture32/sound"):
        data=(ROOT/(k+".py")).read_text("utf8")
        old="from continuum25 import quartet as Q"
        assert data.count(old)==1
        data=data.replace(old,"from frontier36 import pressure as Q")
        yield k+".py",data.replace("Q.wave.","Q.")
    yield "inverse29/sampling.py","import numpy as np\n"+take("inverse29/sampling","uniform")
    yield "aperture32/tracks.py","import numpy as np\n"+take("aperture32/tracks","reflect","find")
    yield "aperture32/data.py",(
        "from types import SimpleNamespace\nfrom resolve31 import plan as A,sensor_pairs\n"
        "C=SimpleNamespace(A=A)\nI=A.I\nGRID,FIXED=sensor_pairs.measurements()\n")
    yield "relay35/guard.py",(
        "import numpy as np\nfrom aperture32 import data as D\nMODE=D.C.A.MODE\n"
        +take("relay35/guard","addresses","units"))
    yield "reach33/study.py",(
        "import torch,numpy as np\nfrom aperture32 import data as D\n"+take("reach33/study","source"))
    yield "relay34/study.py",(
        "import torch,numpy as np\nfrom reach33 import study as S\n"+"CASES=(\"Layer\",\"Gauss\",\"path\",\"eddy\",\"periodic\")\n"+take("relay34/study","data"))
    yield "relay35/source.py",(
        "import torch,numpy as np\nfrom aperture32 import data as D\nfrom relay34 import study as S\n"
        +take("relay35/source","make","panel","synthetic","select"))
    yield "relay35/study.py",(
        "import torch,numpy as np\nfrom aperture32 import data as D,nonlinear as N\n"
        "from reach33 import innovation\nfrom resolve31 import learn\nfrom escape30 import budget\n"
        "from frontier36 import bridge,branch,aperture,chart,flight\nfrom . import source,path,chain,jets,shell,robust,gauge,losses,martingale,dispersion\n"
        +"STEPS=8192\nCAP=40.\nOLD="+repr(older())+"\n"+take("relay35/study","create","fit","training"))


def older():
    for s in ast.parse((ROOT/"relay35/study.py").read_text("utf8")).body:
        if isinstance(s,ast.Assign)and getattr(s.targets[0],"id","")=="OLD":
            return ast.literal_eval(s.value)
    raise ValueError("missing OLD")


def tree(package):
    dest={}
    for f,expected in zip(LEGACY,DIGESTS):
        with zipfile.ZipFile(package/f)as z:
            pins=z.read("pins.sha256")
            assert sha256(pins).hexdigest()==expected
            for entry in pins.decode().splitlines():
                h,k=entry.split("  ")
                if not k.endswith((".py",".json")):continue
                assert k not in dest and ".." not in k and not k.startswith("/")
                b=z.read(k)
                assert sha256(b).hexdigest()==h
                dest[k]=b
    for k,v in additions():
        assert k not in dest,k
        dest[k]=v.encode("utf8")
    # Keep the five original source wavelets when SciPy is absent on GPU nodes.
    from escape30.soundcheck import signal
    a=io.BytesIO()
    np.save(a,signal("cpu").numpy(),allow_pickle=False)
    dest["escape30/pulses.npy"]=a.getvalue()
    k="escape30/soundcheck.py"
    src=dest[k].decode()
    x,y=src.index("def signal("),src.index("def profiles(")
    replacement='def signal(device):\n    from pathlib import Path\n    return torch.as_tensor(np.load(Path(__file__).with_name("pulses.npy"),allow_pickle=False),device=device)\n\n\n'
    dest[k]=(src[:x]+replacement+src[y:]).encode()
    return dest


def build(package,destination,prefix="Forward36"):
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
