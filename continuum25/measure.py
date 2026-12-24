"""Verify paired training records and export complete development curves."""
import json,sys,zipfile,hashlib,csv
from pathlib import Path
import numpy as np
from . import intake as I

SCREEN="355db465bff147e6b0601f64bb1fb00dd23686fdd4fd1eaf65793325f48fedd5"
EVO="95ba405af82800bb4ead6f46c7633517c8420af8183f7b9cf5e660e187d70a44"
EAGER="edfcf45fb48f9883498e67d61ae437e0f49596723176ed21ecf83407bedba20c"
ARMS=("Coherent","Dense","Independent","NoMix","NoPhase","Scramble","Reverse","Ordinary")
NEXT=("Cascade","Readout","CascadeFlat","Smooth","CascadeStill","Direct",
      "CascadeMono","CascadeFree","CascadeSplit","CascadeExact","CascadeLocal","Refine")
TRANSIT="ee027cf485ec46c5d63d24ca9e0cacbb06f1ce21d186570ddb1286ebdc442fd6"
PAIRS=("Transit","Free","Weak","NoSign","NoDelay","NoScale","NoStep","Affine",
      "Broad","Short","Flat","NoAnchor","Spectral","Direct","Static","Mismatch")
ORBIT="f645e68d42cdf539c3fc00e09782e346434b9550a562e881311931416cbd9f6c"
ROTATIONS=("Orbit","Scalar","NoPhase","NoBand","Cartesian","NoDiff","NoOrbit","Even",
      "Free","Constant","Pure","NoGain","Center","Raw","Global","Dense")
SECANT="c11edba0d3fb8429dfdbcb02915b2f2ff0e9442f785a1355c4d1d2744a81cf13"
TANGENTS=("Secant","Denoise","NoMap","Weak","NoPair","Direct","NoTeacher","NoCenter",
      "Coupled","Motion","Amplify","Static","Scale","Demean","Ratio","Strong",
      "Pencil","Gated","NoGauge","Residual","OnlyMap","Unscaled","Raw","NoAux")
PANELS=("Layer","Gauss","Plate","Pulse")
KEYS=(*PANELS,"PulseSign","strata","bumps","plume",
      *(k+str(j)for k in I.FAMILIES for j in (1,2,3)),
      *(k+"Brier"for k in PANELS))


def table(path,rows):
    with path.open("w",newline="",encoding="utf8")as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ident(f):
    return hashlib.sha256(f).hexdigest()


def audit(bundle,complete=True):
    with zipfile.ZipFile(bundle)as archive:
        paths=archive.namelist()
        if archive.testzip()is not None or len(set(paths))!=len(paths):
            raise ValueError("corrupt")
        graph=any(p.startswith("graph/")for p in paths)
        stage=any(p.startswith("stage/")for p in paths)
        orbit=any(p.startswith("orbit/")for p in paths)
        secant=any(p.startswith("secant/")for p in paths)
        assert int(secant)+int(orbit)+int(stage)+int(graph)<=1
        modes=I.MODES[:2] if orbit or secant else I.MODES
        solver=TANGENTS if secant else ARMS if graph else ROTATIONS if orbit else PAIRS if stage else NEXT
        seeds=(613837,705219)if secant else tuple(282993+952647*j for j in range(3))if graph else (552051,1376367)if orbit else (911203,)if stage else (844031,)
        steps=(512,2048,4096,8192,12288,16384)if graph else (1024,4096,8192,12288,16384,24576,32768)if stage or orbit or secant else (1024,4096,8192,16384,24576,32768,40960)
        rows=[]
        checks=[]
        meta=[]
        keys=set()
        for p in sorted(paths):
            if not p.startswith("secant/"if secant else "graph/"if graph else "orbit/"if orbit else "stage/"if stage else "large/"):
                continue
            d=json.loads(archive.read(p))
            assert d["code"]==(SECANT if secant else SCREEN if graph else ORBIT if orbit else TRANSIT if stage else EVO)and d["graph"]and "A800"in d["device"]
            if not graph:
                assert d["source"]==SCREEN and len(d["weights"])==64
            item={k:d[k]for k in ("mode","arm","seed","parameters")}
            key=tuple(item.values())[:3]
            assert key not in keys
            keys.add(key)
            assert tuple(x["steps"]for x in d["history"])==steps
            meta.append(dict(**item,sha=ident(archive.read(p)),
                        layout=I.tag(I.arrays()[key[0]]),
                        data=ident(json.dumps([d["meta"],d.get("proof")],sort_keys=True).encode()),
                        model=d["driver"]if graph else d["weights"]))
            for r in d["history"]:
                assert set(r["score"])==set(KEYS)
                row=dict(**item,step=r["steps"],elapsed=r["elapsed"],tick=r["tick"],
                         loss=r["loss"],**{k:r["score"][k]for k in KEYS})
                assert np.isfinite(list(row.values())[2:]).all()
                if not graph:
                    row.update(telemetry=r["util"])
                rows.append(row)
            if graph:
                g="eager/"+p.split("/")[1]
                if g not in paths:
                    assert "replay"not in d
                    continue
                b=json.loads(archive.read(g))
                assert b["code"]==EAGER and not b["graph"]
                assert all(d[k]==b[k]for k in ("mode","arm","seed","parameters","version","meta","proof"))
                assert ident(archive.read(g))==d["oldFile"]
                e=0.
                for u,v in zip(d["history"],b["history"]):
                    assert u["steps"]==v["steps"]
                    e=max(e,abs(u["loss"]-v["loss"]),max(abs(u["score"][k]-v["score"][k])for k in KEYS))
                assert e==d["replay"]
                checks.append(dict(**item,max_abs=e,speed=b["history"][-1]["elapsed"]/d["history"][-1]["elapsed"],
                                   original=d["oldFile"]))
        if complete:
            assert keys=={(m,a,s)for m in modes for a in solver for s in seeds}
            if graph:
                assert len(checks)==sum(p.startswith("eager/")for p in paths)
                assert sum(r["arm"]=="Coherent"and r["max_abs"]==0. for r in checks)>=8
    for m in I.MODES:
        assert len(set(v["data"]for v in meta if v["mode"]==m))<=1
    return rows,checks,meta,steps,solver


def aggregate(bundle,out,sha):
    assert ident(bundle.read_bytes())==sha
    rows,checks,meta,steps,solver=audit(bundle)
    out.mkdir(exist_ok=True,parents=True)
    avg=[]
    for a in solver:
        for m in ("AllLayouts",*(I.MODES[:2]if solver in (ROTATIONS,TANGENTS)else I.MODES)):
            z=[r for r in rows if r["arm"]==a and r["step"]==steps[-1]and
               (m=="AllLayouts"or m==r["mode"])]
            mean={k:float(np.mean([u[k]for u in z]))for k in ("elapsed",*KEYS)}
            avg.append(dict(arm=a,mode=m,n=len(z),**mean))
            if m=="AllLayouts":
                print(a,len(z),*[round(mean[k],3)for k in ("elapsed",*KEYS[:8],"plume1")])
    print("pairs",len(checks),max([r["max_abs"]for r in checks]or [0]))
    if checks:
        print(np.percentile([r["speed"]for r in checks],[0,50,100]))
        table(out/"replay.csv",checks)
    table(out/"curves.csv",rows)
    table(out/"identity.csv",meta)
    table(out/"means.csv",avg)
    (out/"archive.sha256").write_bytes((sha+"  "+bundle.name+"\n").encode())


if __name__=="__main__":
    aggregate(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
