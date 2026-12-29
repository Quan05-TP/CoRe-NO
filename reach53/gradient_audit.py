"""Paired geometric replay after scoring Gradient. See TRANSPORT.md."""
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from . import horizon_forecast as hf, horizon_reduce as hr, horizon_stats as hs
from .aperture_fit import CLOCKS
from .aperture import GAPS, N
from .budget import configure
from .origin import centered, Origin
from .gradient import instruments, trust
from .gradient_study import DESIGN, PANELS, PICKS, CONTRAST, PRNG, UNITS
from .gradient_train import reader
from .evaluate import await_fit
from .horizon_report import table, grouped, mean
from .span_score import rows

KEYS = ("actual", "plane", "fallback", "zero_gain", "improved", "plane_minus_actual",
        "best_vertex", "hull", "oracle_gain", "hull_gap", "on_gain", "off_gain",
        "on_signal", "on_error", "off_error", "weighted_plane_gain", "weighted_fallback_gain",
        "convexity", "hard", "hard_delta", "on_delta", "slope_gain")
RATES = ("weight", "residual", "reject", "trigger", "flat", "wins", "correct_gate")
WIDTH = 3*16+2


def norm(x):
    return x.square().mean(-1).sqrt()


def dot(x, y):
    return (x*y).mean(-1)


def segment(y, a, b):
    d = b-a
    alpha = (dot(y-a, d)/dot(d, d).clamp_min(1.e-80)).clamp(0., 1.)
    return norm(y-a-d*alpha[:, None])


def hull(y, a, b):
    # A posteriori lower bound for any measurable mixture of the
    # two *fixed* directions and the null. The best interior solution
    # is the plane projection if feasible, otherwise try all edges.
    origin = torch.zeros_like(y)
    edge = torch.minimum(segment(y, a, b),
                         torch.minimum(segment(y, origin, a), segment(y, origin, b)))
    u, v, w = dot(a, a), dot(b, b), dot(a, b)
    s, t = dot(y, a), dot(y, b)
    det = u*v-w*w
    c = (v*s-w*t)/det.clamp_min(1.e-90)
    d = (u*t-w*s)/det.clamp_min(1.e-90)
    ok = (det > 1.e-14*u*v) & (c >= 0.) & (d >= 0.) & (c+d <= 1.)
    inner = norm(y-c[:, None]*a-d[:, None]*b)
    return torch.where(ok, torch.minimum(edge, inner), edge)


def extract(net, t):
    dc, init, fallback, scale, unit, _, _ = Origin.path(net, t)
    plane, *metrics = instruments(t, net.banks)
    c, r = trust(metrics, "Gradient")
    pred = (dc+(c*plane+r*fallback))/unit.clamp_min(1.e-20)*unit
    return torch.cat((pred, plane, fallback, c, r), 1)


def describe(y, result, truth):
    pred, plane, latent, gate = result.split((16, 16, 16, 2), -1)
    torch.testing.assert_close(pred, truth, rtol=1.e-5, atol=1.e-8)
    y, a, b, x = map(centered, (y, plane, latent, truth))
    signal, ep, eb, actual = map(norm, (y, y-a, y-b, y-x))
    c, r = gate.unbind(1)
    reject = 1.-c-r
    assert (reject >= -1.e-6).all()
    hard = (c >= .5).double()
    gain = eb-actual
    vertex = torch.minimum(ep, torch.minimum(eb, signal))
    floor = hull(y, a, b)
    slack = 1.e-5*(signal+ep+eb+norm(truth))+1.e-14
    assert (floor <= vertex+slack).all() and (floor <= actual+slack).all()
    weighted = c*ep+r*eb+reject*signal
    assert (actual <= weighted+slack).all()
    vals = dict(actual=actual, plane=ep, fallback=eb, zero_gain=signal-actual, improved=gain,
                plane_minus_actual=ep-actual, best_vertex=vertex, hull=floor, oracle_gain=signal-floor,
                hull_gap=actual-floor, on_gain=hard*gain, off_gain=(1.-hard)*gain, on_signal=hard*signal,
                on_error=hard*actual, off_error=(1.-hard)*actual, weighted_plane_gain=c*(signal-ep),
                weighted_fallback_gain=r*(signal-eb), convexity=weighted-actual,
                hard=hard*ep+(1.-hard)*eb, hard_delta=eb-ep, on_delta=hard*(eb-ep),
                slope_gain=signal-ep, weight=c, residual=r, reject=reject, trigger=hard,
                flat=(norm(x)==0.).double(), wins=(actual<signal).double(),
                correct_gate=((hard>.5)==(ep<eb)).double(), signal=signal)
    scores = torch.stack([vals[k]for k in KEYS+RATES+("signal",)], 1)
    assert torch.isfinite(scores).all()
    return scores


def condensed(a,unit,j,k):
    x=a.cpu().numpy()
    assert np.isfinite(x).all()
    count=np.bincount(unit,minlength=k)
    assert len(count)==k and count.min()>0
    out=np.zeros((k,x.shape[-1]))
    np.add.at(out,unit,x)
    return np.column_stack((out,count))


@torch.no_grad()
def run(root,out,slot,split,lock,seal):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    torch.cuda.set_per_process_memory_fraction(.39)
    fp=root/"fore59a"
    pilot=root/"pilot59a"
    orders=root/"orders59a"
    s,orders_doc,m=hr.require(fp,orders,root/"split59a",seal,lock,split,DESIGN)
    guide=orders_doc["runs"][slot]
    effects=[]
    files={}
    for tick in CLOCKS:
        net,doc=reader(root,"Gradient",slot,tick)
        assert guide["reader"]["Gradient"]["file"]==doc["file"]
        for p,nunit in zip(PANELS,UNITS):
            info=m["panels"][p]
            a,b,key=hf.inputs(pilot,root/"extra59a",p,DESIGN)
            assert key==info["extra"]
            v=torch.from_numpy(hf.packets(a,b)).cuda()
            q=torch.cat([extract(net,t)for t in v.split(768)]).reshape(3,len(a[0]),N,WIDTH)
            z=hf.file(fp,slot,tick,"Gradient",p,DESIGN)
            assert ar.stamp(z)==s["files"][z.relative_to(fp).as_posix()]
            truth=torch.from_numpy(np.load(z,allow_pickle=False)).cuda()
            torch.testing.assert_close(q[:,:,:,:16],truth,atol=1.e-8,rtol=1.e-5)
            choices=ar.load(orders/tick/str(slot)/(p+".npz"),guide["stage"][tick]["files"][p])
            ans=ar.load(root/"answer59a"/(p+".npz"),info["answer"])
            y=torch.tensor(ans["y"],device="cuda",dtype=torch.float64)
            x=torch.arange(len(y),device="cuda")
            for j,g in enumerate(GAPS):
                for h in PICKS:
                    idx=torch.as_tensor(choices["choice"][j,:,DESIGN.choices.index(h)],device="cuda").long()
                    win=describe(y,q[j,x,idx].double(),truth[j,x,idx].double())
                    f=out/tick/str(slot)/f"{p}_{h}_{g}.npz"
                    files[f.relative_to(out).as_posix()]=ar.pack(f,totals=condensed(win,ans["unit"],j,nunit))
                    for k in [0]+sorted(np.unique(ans["scale"]).tolist()):
                        use=ans["scale"]==k if k else np.ones(len(y),bool)
                        t=win[torch.as_tensor(use,device="cuda")].sum(0).cpu().numpy()
                        r={name:t[i]/(t[-1] if name in KEYS else use.sum())for i,name in enumerate(KEYS+RATES)}
                        effects.append(dict(panel=p,clock=tick,gap=g,plan=h,pitch=k,slot=slot,**r))
            print("done",tick,p,flush=True)
    path=out/f"stage{slot}.csv"
    rows(path,effects)
    ar.put(path.with_suffix(".json"),dict(files=files,sha=ar.stamp(path),seal=seal))
    print("end",slot,flush=True)


def summarize(samples,plan,p,device="cuda"):
    # samples [paired seed, unit, sums incl. signal and count].
    sums=np.stack(samples)
    n=len(KEYS)
    assert sums.shape==(8,UNITS[PANELS.index(p)],n+len(RATES)+2)
    assert np.all(sums[:,:,-2:]==sums[:1,:,-2:])
    def double(v):return torch.as_tensor(v,dtype=torch.float64,device=device)
    records=[]
    flat=double(sums.reshape(-1,sums.shape[-1]))
    for s in range(0,len(plan.seeds),1024):
        sel=slice(s,s+1024)
        b=double(plan.panels[p][sel])
        w=double(plan.seeds[sel])
        z=(w[:,:,None]*b[:,None]).flatten(1)@flat
        assert (z[:,-2:]>0.).all()
        pooled=torch.cat((z[:,:n]/z[:,[-2]],z[:,n:-2]/z[:,[-1]]),1)
        records.append(pooled.cpu().numpy())
    result=np.concatenate(records)
    x=sums.sum(1)
    expected=np.concatenate((x[:,:n]/x[:,[-2]],x[:,n:-2]/x[:,[-1]]),1)
    np.testing.assert_allclose(result[1:9],expected,rtol=1.e-9,atol=1.e-12)
    np.testing.assert_allclose(result[0],expected.mean(0),rtol=1.e-9,atol=1.e-12)
    return result


def export(x,p,tick,g,policy):
    gains=KEYS+RATES
    v=dict(zip(gains,x.T))
    np.testing.assert_allclose(v["zero_gain"],v["weighted_plane_gain"]+
                               v["weighted_fallback_gain"]+v["convexity"],rtol=1.e-8,atol=1.e-9)
    np.testing.assert_allclose(v["improved"], v["on_gain"]+v["off_gain"], atol=1.e-10)
    # Covariance for a mixed panel. The pooled rate includes between-panel variation.
    v["gate_covariance"] = v["on_delta"]-v["trigger"]*v["hard_delta"]
    if (v["on_signal"]>1.e-14).all():
        v["on_relative"]=v["on_error"]/v["on_signal"]
    if (v["on_signal"]<1.-1.e-14).all():
        v["off_relative"]=v["off_error"]/(1.-v["on_signal"])
    for name,a in v.items():
        lo,hi=np.quantile(a[9:],[.025,.975])
        yield dict(clock=tick,gap=g,plan=policy,panel=p,metric=name,estimate=a[0],lo=lo,hi=hi,
                   positive=int((a[1:9]>0).sum()))


def collect(out,seal):
    configure()
    data=[]
    all_files={}
    for i in range(8):
        await_fit(out/f"lane{i}.log",i,timeout=9800)
        path=out/f"stage{i}.json"
        doc=ar.get(path)
        assert doc["seal"]==seal
        assert all_files.keys().isdisjoint(doc["files"].keys())
        all_files.update(doc["files"])
        data.extend(table(out,path.stem,doc["sha"]))
    stats=[]
    grouped_data=grouped(data,("panel","clock","gap","plan","pitch"))
    for label,part in grouped_data:
        assert len(part)==8 and {int(v["slot"])for v in part}==set(range(8))
        stats.append(dict(**label,**mean(part,KEYS+RATES)))
    plan=hs.design(hs.DRAWS,PRNG,count=8,sizes=dict(zip(PANELS,UNITS)))
    checks=[]
    for tick in CLOCKS:
        for g in GAPS:
            for h in PICKS:
                macro={name:0. for name in CONTRAST}
                for j,p in enumerate(PANELS):
                    def one(slot):
                        k=f"{tick}/{slot}/{p}_{h}_{g}.npz"
                        return ar.load(out/k,all_files[k])["totals"]
                    x=summarize([one(slot)for slot in range(8)],plan,p)
                    checks.extend(export(x,p,tick,g,h))
                    for name,weight in CONTRAST.items():macro[name]+=weight[j]*x
                for name,x in macro.items():checks.extend(export(x,name,tick,g,h))
                print("bootstrap",tick,g,h,flush=True)
    rows(out/"span.csv",stats)
    rows(out/"scores.csv",checks)
    ar.put(out/"summary.json",dict(files={"span":ar.stamp(out/"span.csv"),"scores":ar.stamp(out/"scores.csv")},
            seal=seal,prng=PRNG,draws=hs.DRAWS))
    print("complete",len(stats),len(checks),ar.stamp(out/"summary.json"),flush=True)


if __name__=="__main__":
    op,root,split,lock,seal=sys.argv[1:]
    home=Path(root)
    out=home/"span59a"
    if op=="collect":collect(out,seal)
    else:run(home,out,int(op),split,lock,seal)
