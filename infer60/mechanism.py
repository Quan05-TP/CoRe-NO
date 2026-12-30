"""Post-release diagnostics. No statistic here is available to the predictor."""
from pathlib import Path
import io, zipfile, sys
import torch
import numpy as np
from reach53.budget import configure
from . import ledger62, ledger63, forecast62, forecast63
from .anatomy import field, center, norm
from .report import read, aggregate

ar, table = ledger62.ar, ledger62.table
BASE = ("Witness","ExactH53","OnlyLaw","WithoutCheck","Gradient","OneSweep",
        "NoAnchor","NoAtom","Boundary","AKR","Trace","Static","Zero")
NEW = ("WaveSet","Continuation","SparseOnly","NoCarrier","NoPhase","NoHeldFace")
SCHEME = {62: (ledger62,forecast62,BASE), 63: (ledger63,forecast63,NEW+BASE)}


def project(x,y,a):
    """Each row has all placements for a single prediction path.
    Common-scale and instance-wise oracles see targets, even when they
    happen to agree with a feasible fixed policy. No oracle is scored.
    """
    x = center(x)
    y = center(y)
    n = len(y)
    idx = torch.arange(n,device=x.device)
    chosen = x[idx,a]
    r = field(chosen,y)
    signal = norm(y)
    total = signal.sum()
    length = norm(x)
    along = (x*y[:,None]).mean(-1)/length.clamp_min(1.e-50)
    errors = norm(y[:,None]-x)
    hold = (signal.square()[:,None]-along.square()).clamp_min(0)
    axis = hold.sqrt()
    ray = (signal.square()[:,None]-along.relu().square()).clamp_min(0).sqrt()
    one = torch.nn.functional.one_hot(a,6).double()
    def score(d): return (d.sum()/total).item()
    fixed = errors.sum(0)
    best = fixed.argmin()
    best_loss = (fixed.min()/total).item()
    unpaid = score(errors.amin(1))
    matched = score((errors*one.mean(0)[None]).sum(1))
    negative = score(signal*(along[idx,a]<0))
    wrong = score(signal*(along[idx,a]<=0))
    signed = score(axis[idx,a])
    oracle_dir = score(ray.amin(1))
    oracle_signed = score(axis.amin(1))
    null_or_actual = score(torch.minimum(errors[idx,a],signal))
    # Fraction of the normalized error arising on exactly flat targets.
    flat = score(errors[idx,a]*(signal==0))
    assert abs(r["loss"]-score(errors[idx,a]))<1.e-11
    assert abs(r["direction"]-score(ray[idx,a]))<1.e-7
    assert oracle_signed <= oracle_dir+1.e-9 and oracle_dir <= unpaid+1.e-7
    assert unpaid <= min(best_loss,r["loss"])+1.e-9
    assert min(1.,r["loss"])+1.e-9>=r["calibrated"]>=r["direction"]-1.e-7
    assert abs(1-r["loss"]-(r["good"]-r["bad"]))<1.e-10
    assert abs(signed-(r["direction"]-r["reversal"]))<1.e-7
    assert abs(null_or_actual-(1-r["good"]))<1.e-10
    assert abs(score(errors[:,best])-best_loss)<1.e-8
    return dict(**r,negative_signal=negative,nonpositive_signal=wrong,
                signed=signed,null_or_actual=null_or_actual,flat_noise=flat,
                fixed=best_loss,matched=matched,uniform=score(errors.mean(1)),
                action=unpaid,action_ray=oracle_dir,action_axis=oracle_signed,
                uniform_dir=score(ray.mean(1)),all_fixed_dir=(ray.sum(0).min()/total).item(),
                fixed_oracle_gap=best_loss-unpaid,agency=matched-r["loss"])


@torch.no_grad()
def run(home,root,slot,gen,key):
    configure()
    assert torch.cuda.device_count()==1
    led,fr,methods=SCHEME[gen]
    report=home/led.REPORT
    manifest=ar.get(report/"manifest.json")["sha256"]
    assert manifest["proof/sealed.json"]==key
    # The official independent recomputation must be available first.
    assert ar.stamp(report/"confirmation.csv")==manifest["confirmation.csv"]
    rec,tickets=led.sealed(home,key)
    reg=led.split(home)
    rows=[]
    def tt(x):return torch.as_tensor(x,dtype=torch.double,device="cuda")
    for p in led.PANELS:
        truth=ar.load(led.thefile(home/f"answer{gen}a",p),reg[p]["answer"])
        stamps=tickets["tickets"][str(slot)]
        orders=ar.load(led.thefile(home/led.CHOICE/str(slot),p),stamps["files"][p])
        _,units=fr.inputs(home,p,reg)
        assert ar.sha(units.tobytes())==rec["units"][p]
        s=tt(units)
        y=tt(truth["y"])
        assert y.shape==(led.COUNTS[p],16) and torch.isfinite(y).all()
        for j,t in enumerate(led.TICKS):
            a=torch.as_tensor(orders["picks"][j,:,0],device="cuda",dtype=torch.long)
            pred,_=fr.frames(home,p,slot,t,rec)
            for m in methods:
                entry=project(tt(pred[m])*s,y,a)
                assert all(np.isfinite(v) for v in entry.values())
                rows.append(dict(generation=gen,clock=t,panel=p,method=m,slot=slot,**entry))
            del pred
            print("complete",slot,p,t,flush=True)
    file=root/f"row{slot}.csv"
    table(file,rows)
    ar.put(file.with_suffix(".json"),dict(predictions=key,rows=len(rows),digest=ar.stamp(file)))
    print("end",slot,flush=True)


def join(home,roots):
    out=home/"paths64a"
    out.mkdir(exist_ok=True)
    rows=[]
    for gen,base in zip((62,63),roots,strict=True):
        led,_,methods=SCHEME[gen]
        official=home/led.REPORT
        proof=ar.get(official/"manifest.json")["sha256"]
        for i in range(8):
            f=base/f"row{i}.csv"
            meta=ar.get(f.with_suffix(".json"))
            assert meta["predictions"]==proof["proof/sealed.json"]
            these=list(read(f,meta["digest"]))
            assert len(these)==meta["rows"]==len(led.PANELS)*2*len(methods)
            assert {int(r["slot"])for r in these}=={i}
            rows.extend(these)
    data=list(aggregate(rows,("generation","clock","panel","method")))
    assert all(r["entries"]==8 for r in data)
    assert len(data)==sum(2*len(m)*len(l.PANELS)for l,_,m in SCHEME.values())
    # Convert the descriptive predictions back to the primary metric
    # and compare to an independently released table at the reader level.
    gaps=[]
    for g,(led,_,_)in SCHEME.items():
        path=home/led.REPORT
        digest=ar.get(path/"manifest.json")["sha256"]
        direct={(r["clock"],r["panel"]):float(r["error" if g==62 else "outcome"])
                for r in read(path/"diagnostics.csv",digest["diagnostics.csv"])}
        for r in data:
            if int(r["generation"])==g and r["method"]==led.PRIMARY:
                delta=abs(direct[r["clock"],r["panel"]]-r["loss"])
                assert delta<1.e-8,delta
                gaps.append(delta)
                print(r["clock"],r["panel"],*[round(r[k],6)for k in
                      ("loss","calibrated","direction","signed","norm","mean_cos",
                       "action","action_ray","negative_signal","inactive","agency")])
    print("max_delta",max(gaps),"checked",len(gaps))
    assert len(gaps)==24
    table(out/"by_seed.csv",rows)
    table(out/"summary.csv",data)
    stamps={f:ar.stamp(out/f)for f in ("by_seed.csv","summary.csv")}
    ar.put(out/"manifest.json",dict(sha256=stamps))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w")as z:
        for k in sorted((*stamps,"manifest.json")):
            z.writestr(zipfile.ZipInfo(k),(out/k).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    sha=ar.sha(buf.getvalue())
    name="paths64_"+sha[:12]+".zip"
    ar.write(home/name,buf.getvalue())
    print("archive",name,len(buf.getvalue()),sha,flush=True)


if __name__=="__main__":
    if sys.argv[1]=="join":
        join(Path(sys.argv[2]),[Path(k) for k in sys.argv[3:]])
    else:
        job,slot,home,gen,key=sys.argv[1:]
        run(Path(home),Path(job),int(slot),int(gen),key)
