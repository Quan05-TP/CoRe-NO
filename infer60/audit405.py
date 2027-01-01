"""Where do held measured results differ? Post-hoc aperture diagnosis, no refitting."""
from pathlib import Path
import sys,time,math,csv
import numpy as np
from . import score402 as s,freeze401 as f,array387 as v,acquire386 as a
from .registry import ar,table
from .report69 import archive
ROOT="audit405a"
LOCK="f86b20c12ce19ae0783b01c54f5bb9323efcc9d092fbf3e1340b989728495527"
def read(home,name):
    p=home/s.ROOT/"sealed.json"
    assert ar.stamp(p)==LOCK
    assert ar.stamp(p.parent/name)==ar.get(p)["sha256"][name]
    with (p.parent/name).open()as fi:return list(csv.DictReader(fi))
def groups(data,key):
    tags=sorted({tuple(r[t]for t in key)for r in data})
    for tag in tags:
        yield dict(zip(key,tag)),[r for r in data if tuple(r[t]for t in key)==tag]
def main(root,home):
    rows=read(home,"objects.csv")
    data=read(home,"sectors.csv")
    tab=[];sec=[];ab=[]
    methods=("Chord","WithoutOpposite","NoOpposite","Phase","Proper","Shadow","MaskEarly","MaskNet","Nearby","Local","Adapt","Blend","PatchBlend","Stack","PatchStack","Open","AllViews","PatchIncrement","Increment","Constrained")
    for key,part in groups(data,("device","layout","sector","method")):
        assert len(part)==24
        sec.append(dict(**key,count=part[0]["count"],wave=np.mean([float(x["wave"])for x in part])))
    for key,part in groups(rows,("device","layout")):
        terms=sorted({x["subject"]for x in part})
        assert len(terms)==24
        lookup={(p["subject"],p["method"]):p for p in part}
        for metric in ("wave","central","low","mid","high","centerTime","outerTime","tailTime"):
            arr=np.array([[float(lookup[t,k][metric]) for k in methods]for t in terms])
            assert np.isfinite(arr).all()
            for j,method in enumerate(methods):
                x=arr[:,j];y=arr[:,0];delta=x-y
                pk=delta.argmin()
                tab.append(dict(**key,metric=metric,method=method,ref=x.mean(),target=y.mean(),pct=100.*(1.-y.mean()/x.mean()),
                       drop=delta.mean(),median=np.median(delta),wins=int(np.sum(delta>0.)),worst=terms[pk],worstDrop=delta[pk],
                       withoutWorst=np.delete(delta,pk).mean(),sd=delta.std()))
            if key["layout"]in ("gap","hole","outer")and metric in ("wave","central"):
                q=arr.mean(0)
                print(key["device"],key["layout"],metric," ".join(f"{m} {q[methods.index(m)]:.4f}"for m in ("Chord","MaskEarly","PatchStack","Adapt","Open","WithoutOpposite")))
    # In particular compare a sharp and smooth rule separately in the gap and remaining sparse sectors.
    names=("Chord","MaskEarly","PatchStack","Open","WithoutOpposite","PatchIncrement","Shadow")
    for j in range(2):
        d=v.measured(home,j)
        tr,te=a.mask(d.n,"gap")
        ix=(te>=3*d.n//8)&(te<5*d.n//8)
        q=np.abs(np.cos(.5*(d.angle[te,None]-d.angle[tr])))*1.e3*d.radius[te,None]
        for k in range(1,48,2):
            obj=d.ids[6+k//2]
            z=v.preprocess(np.stack([d.trace(obj,w,te)[0]for w in a.WL]))
            p=home/f.ROOT/f"d{j}i{k}.npz"
            ledger=ar.get(home/f.ROOT/"sealed.json")
            assert ar.stamp(p)==ledger["predictions"][j*48+k]
            with np.load(p,allow_pickle=False)as g:pred=g["est"]
            den=(abs(z)**2).sum((1,2))
            for tag,take in (("hole",ix),("outer",~ix),("noChord",ix&(q.min(1)>np.sqrt(128.))),("inside8",ix&(q.min(1)<=8.))):
                if not take.any():continue
                ref=z[:,take];mag=(abs(ref)**2).sum((1,2))
                for key in names:
                    x=pred[f.NAMES.index(key)][:,take]
                    err=(abs(x-ref)**2).sum((1,2))
                    power=(abs(x)**2).sum((1,2))
                    cross=(ref.conj()*x).real.sum((1,2))
                    ab.append(dict(device=j,subject=obj,sector=tag,method=key,count=int(take.sum()),share=(mag/den).mean(),
                             wave=np.sqrt(err/mag).mean(),mseContribution=(err/den).mean(),
                             energy=(power/mag).mean(),coherence=(cross/np.sqrt(power*mag).clip(1.e-30)).mean(),
                             excess=((power-cross)/mag).mean()))
    ledger=[]
    for key,part in groups(ab,("device","sector","method")):
        assert len(part)==24
        ledger.append(dict(**key,**{k:np.mean([float(x[k]) for x in part])for k in part[0]if k not in key and k!="subject"}))
    files=[]
    for name,data in (("matched.csv",tab),("distance.csv",sec),("decompose.csv",ab),("partition.csv",ledger)):
        table(root/name,data)
        files.append(name)
    ar.put(root/"sealed.json",dict(lock=LOCK,files={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack405_")
if __name__=="__main__":
    root,home=Path(sys.argv[1]),Path(sys.argv[2])
    assert root.name==ROOT
    main(root,home)
