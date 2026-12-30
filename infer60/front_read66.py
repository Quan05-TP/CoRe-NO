"""Apply the sealed H66 strategies to a different, completely specified prior."""
from pathlib import Path
import sys,io,zipfile
import numpy as np
import torch
from reach53.budget import configure
from reach53.aperture import NAMES,N,design,make_packet
from reach53.frontier_train import restore
from reach53.horizon_forecast import kernels,traces
from . import fit,match66,learn66,layer66
from .ledger66 import ar,locked,units,TICKS,SLOTS,table
from .orders import initial
from .front66 import FOLDER,GAPS,rms,first_min

NETS=("Interleave","NoFront","Gradient","ProfileMedian")
BASE=("Zero","AKR","Trace")
GRADES=("KnownPrior","Matched","Uniform")+NAMES+layer66.NEW
BANK="decode66a"


def data(home,g):
    dest=home/FOLDER
    doc=ar.get(dest/("census%d.json"%g))
    d=ar.load(dest/("prior%d.npz"%g),doc["cache"])
    assert d["risk"].shape==(len(d["mass"]),N)
    assert np.isclose(d["w"].sum(),1.)
    return d


def truth(d):
    return float(d["w"]@rms(d["y"]))


def risk(d,j,y):
    assert y.shape==(len(d["packet"+str(j)]),16) and np.isfinite(y).all()
    z=y.astype("d")
    z-=z.mean(1,keepdims=True)
    value=d["w"]*rms(d["y"]-z[d["which"+str(j)]])
    charge=np.bincount(d["pilot"],weights=value)
    assert (charge+2.e-10>=d["risk"][:,j]).all()
    return charge


def analytic(home,g):
    d=data(home,g)
    res={name:[] for name in BASE}
    for j,plan in enumerate(design(g)):
        x=d["packet"+str(j)]-.5
        values={**kernels(x,plan),**traces(x,plan)}
        for name in BASE:res[name].append(risk(d,j,values[name]))
    out={k:np.stack(v,1)for k,v in res.items()}
    np.testing.assert_allclose(out["Zero"].sum(0),truth(d),rtol=1.e-11,atol=1.e-11)
    dest=home/BANK
    h=ar.pack(dest/("base%d.npz"%g),**out)
    ar.put(dest/("base%d.json"%g),dict(sha=h))
    print("analytic",g,{k:v.sum(0).min()/truth(d) for k,v in out.items()},flush=True)


@torch.no_grad()
def actions(doc,slot,t,home,g,d):
    _,records=learn66.audit(home,slot,t)
    v=initial(units(d["initial"].astype("f")-.5)[0],g)
    obs=torch.tensor(v)
    choices={}
    for k in layer66.NEW:
        meta,path=records[k]
        assert meta["file"]==doc["choose/"+t+"/"+k]
        net=restore(layer66.factory(k),path,t,"cpu")
        outputs=torch.cat([net.scores(b)[0] for b in obs.split(256)])
        assert outputs.shape==(len(obs),N) and torch.isfinite(outputs).all()
        choices[k]=np.eye(N)[outputs.argmax(1).numpy()]
    m=d["mass"]
    p=m@choices[layer66.PRIMARY]
    choices["KnownPrior"]=np.eye(N)[first_min(d["risk"]/m[:,None])]
    choices["Matched"]=np.broadcast_to(p,(len(m),N))
    choices["Uniform"]=np.full((len(m),N),1./N)
    for j,k in enumerate(NAMES):choices[k]=np.broadcast_to(np.eye(N)[j],(len(m),N))
    assert set(choices)==set(GRADES)
    return choices


@torch.no_grad()
def evaluate(home,lock,slot,t,g):
    d=data(home,g)
    folder=home/BANK
    stamp=ar.get(folder/("base%d.json"%g))["sha"]
    scores=ar.load(folder/("base%d.npz"%g),stamp)
    doc=lock["orders"][str(slot)]["weights"]
    choices=actions(doc,slot,t,home,g,d)
    for k in NETS:
        meta,path=fit.check(match66.stage(home,k),slot,k)
        assert meta["file"]==doc["read/both/"+k]
        net=restore(match66.factory(k),path,t,"cpu")
        vals=[]
        for j in range(N):
            q,scale=units(d["packet"+str(j)].astype("f")-.5)
            x=make_packet(q,j,g,np.ones(len(q)))
            y=torch.cat([net(b)for b in torch.tensor(x).split(256)]).numpy()*scale
            vals.append(risk(d,j,y))
        scores[k]=np.stack(vals,1)
    norm=truth(d)
    residual=d["risk"].min(1).sum()/norm
    rows=[]
    for name in GRADES:
        sel=choices[name]
        freq=d["mass"]@sel
        optimum=(sel*d["risk"]).sum()/norm
        for reader in NETS+BASE:
            actual=(scores[reader]*sel).sum()/norm
            assert residual-2.e-8<=optimum<=actual+2.e-8
            rows.append(dict(gap=g,slot=slot,clock=t,reader=reader,choice=name,
                actual=float(actual),selection=float(optimum-residual),decoding=float(actual-optimum),
                optimum=float(optimum),prior=float(residual),**dict(zip(("p"+n for n in NAMES),freq.tolist()))))
    res=[r for r in rows if r["reader"]==NETS[0] and r["choice"]==layer66.PRIMARY][0]
    print("applied",slot,t,g,*[round(res[a],7)for a in ("actual","prior","selection","decoding")],flush=True)
    return rows


def run(home,key,slot):
    lock=locked(home,key)
    rows=[]
    for t in TICKS:
        for g in GAPS:rows.extend(evaluate(home,lock,slot,t,g))
    ar.put(home/BANK/("paired%d.json"%slot),dict(lock=key,rows=rows))
    print("end",slot,flush=True)


def report(home,key):
    locked(home,key)
    dest=home/BANK
    src=home/FOLDER
    out=dest/"aggregate"
    tags={f:ar.stamp(src/f)for f in ("check.json","census14.json","census4.json")}
    tags.update({f:ar.stamp(dest/f)for f in [("paired%d.json"%s) for s in SLOTS]+["base14.json","base4.json"]})
    checks=ar.get(src/"check.json")
    assert checks["error"]<2.e-12
    theory=[]
    for g in GAPS:
        doc=ar.get(src/("census%d.json"%g))
        checks[str(g)]=dict(summary=doc["summary"],witness=doc["witness"])
        theory.extend(doc["rows"])
    rows=[]
    for slot in SLOTS:
        q=ar.get(dest/("paired%d.json"%slot))
        assert q["lock"]==key and all(k["slot"]==slot for k in q["rows"])
        rows.extend(q["rows"])
    fields=("gap","clock","reader","choice")
    group={}
    for r in rows:
        group.setdefault(tuple(r[a]for a in fields),[]).append(r)
    assert len(group)==len(GAPS)*len(TICKS)*len(NETS+BASE)*len(GRADES)
    summary=[]
    for z,items in sorted(group.items()):
        assert [v["slot"]for v in items]==list(SLOTS)
        stats={c:float(np.mean([v[c]for v in items])) for c in items[0]if c not in fields+("slot",)}
        r=dict(zip(fields,z),**stats)
        assert np.isclose(stats["actual"],stats["prior"]+stats["selection"]+stats["decoding"])
        summary.append(r)
        if r["reader"]=="Interleave"and r["choice"] in ("Intercept","Matched","KnownPrior"):
            print(*z,*[round(stats[k],6)for k in ("actual","prior","selection","decoding")])
    table(out/"theory.csv",theory)
    table(out/"paired.csv",rows)
    table(out/"summary.csv",summary)
    ar.put(out/"checks.json",dict(lock=key,files=tags,**checks))
    names=("theory.csv","summary.csv","paired.csv","checks.json")
    ar.put(out/"manifest.json",dict(sha256={k:ar.stamp(out/k)for k in names}))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as zipf:
        for k in names+("manifest.json",):
            zipf.writestr(zipfile.ZipInfo(k),(out/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    h=ar.sha(buf.getvalue())
    f=home/("front66_"+h[:12]+".zip")
    ar.write(f,buf.getvalue())
    print("archive",f.name,len(buf.getvalue()),h,flush=True)


if __name__=="__main__":
    configure()
    home=Path(sys.argv[1])
    if sys.argv[2]=="base":analytic(home,int(sys.argv[3]))
    elif sys.argv[2]=="release":report(home,sys.argv[3])
    else:
        slot=int(sys.argv[2])
        assert slot in SLOTS
        run(home,sys.argv[3],slot)
