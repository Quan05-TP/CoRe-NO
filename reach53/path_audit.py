"""Post-seal geometry of signed predictions. See PATH_AUDIT.md."""
import itertools
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from . import horizon_forecast as hf, horizon_reduce as hr
from . import horizon_stats as hs
from .aperture_fit import CLOCKS
from .aperture import GAPS, N
from .budget import configure
from .path_operator import centered, K
from .path_study import DESIGN, PANELS, PICKS, CONTRAST, PRNG, UNITS
from .path_train import reader
from .evaluate import await_fit
from .horizon_report import table, grouped, mean
from .span_score import rows

KEYS = ("initial", "line", "span", "hull", "actual", "convex_cost", "choice_cost",
        "gain", "opportunity", "improved", "potential_drop", "initial_drop")
RATES = ("sign_ok", "cosine", "flat_mass", "rank", "correct", "valid")
WIDTH = 16*3 + 18*K


def norm(x):
    return x.square().mean(-1).sqrt()


def dot(x, y):
    return (x*y).sum(-1, True)


def affine_project(y, support):
    """Batched projection. Lift an orthogonal basis back to barycentric constraints.

    Use two-pass modified Gram-Schmidt. Redundant directions contribute zero.
    Even when the returned coordinates for dependent points are infeasible,
    each attainable optimum has a representation on an independent subset.
    """
    base = support[:, 0]
    n, k, _ = support.shape
    axis = torch.eye(k, dtype=y.dtype, device=y.device)
    weights = axis[0].expand(n, k)
    result = base
    rank = torch.zeros_like(y[:, 0])
    basis = []
    for j in range(1, k):
        candidate = support[:, j] - base
        orig = dot(candidate, candidate)
        lift = (axis[j] - axis[0]).expand(n, k)
        for _ in range(2):
            for u, a in basis:
                coeff = dot(u, candidate)
                candidate = candidate - coeff*u
                lift = lift - coeff*a
        size = dot(candidate, candidate)
        valid = (size > orig*1.e-24) & (size > 1.e-120)
        inv = torch.where(valid, size.clamp_min(1.e-120).rsqrt(), 0.)
        u, a = candidate*inv, lift*inv
        basis.append((u, a))
        coeff = dot(u, y - base)
        result = result + coeff*u
        weights = weights + coeff*a
        rank = rank + valid[:, 0].to(rank.dtype)
    return result, weights, rank


def projections(y, support):
    assert y.dtype == support.dtype == torch.float64
    assert support.shape == (len(y), K, y.shape[-1])
    assert (support[:, 0] == 0.).all()
    full, bary, rank = affine_project(y, support)
    # Every evaluated candidate is in the hull. Clamping gives a legal
    # upper bound for infeasible faces and leaves the optimal face intact.
    best = norm(y)
    for size in range(1, K+1):
        scores = []
        for which in itertools.combinations(range(K), size):
            points = torch.stack([support[:, j] for j in which], 1)
            if size == 1:
                candidate = points[:, 0]
            else:
                if size == K:
                    w = bary
                else:
                    _, w, _ = affine_project(y, points)
                w = w.clamp_min(0.)
                w = w / w.sum(1, True).clamp_min(1.e-30)
                candidate = (w[:, :, None]*points).sum(1)
            scores.append(norm(y-candidate))
        best = torch.minimum(best, torch.stack(scores, 1).amin(1))
    return norm(y-full), best, rank


def extract(net, t):
    dc, initial, output, unit, supports, probs, widths = net.path(t)
    return torch.cat(((dc+output)*unit, initial*unit, output*unit,
                      supports.flatten(1)*unit, probs, widths*unit), 1)


def describe(y, result, truth):
    pred, base, out, points, p, r = result.split((16, 16, 16, K*16, K, K), -1)
    torch.testing.assert_close(pred, truth, rtol=1.e-5, atol=1.e-8)
    y = centered(y)
    base = centered(base)
    out = centered(out)
    support = centered(points.reshape(-1, K, 16))
    span, hull, rank = projections(y, support)
    initial = norm(y-base)
    signal = norm(y)
    est = centered(truth)
    actual = norm(y-est)
    proj = (dot(y, base) / dot(base, base).clamp_min(1.e-100))*base
    line = norm(y-proj)
    def cost(u):
        return (p*((support-u[:, None]).square().mean(-1)+r.square()).sqrt()).sum(1)
    first, last, zero = cost(base), cost(out), cost(out*0.)
    eps = 2.e-5*(norm(support).amax(1)+norm(truth)+initial+signal+r.amax(1))+1.e-14
    for a, b in ((span, hull), (hull, signal), (hull, actual), (last, first), (line, initial)):
        assert (a <= b + eps).all(), (a-b-eps).max().item()
    valid = (signal > 0.) & (norm(est) > 0.)
    cosine = (est*y).mean(1) / (norm(est)*signal).clamp_min(1.e-90)
    vals = dict(initial=initial, line=line, span=span, hull=hull, actual=actual,
                convex_cost=hull-span, choice_cost=actual-hull, gain=signal-actual,
                opportunity=signal-hull, improved=initial-actual, potential_drop=first-last,
                initial_drop=zero-first, sign_ok=(cosine > 0.).double(), cosine=cosine,
                flat_mass=p[:, 0], rank=rank, correct=(actual < signal).double(),
                valid=valid.double(), signal=signal)
    torch.testing.assert_close(span+vals["convex_cost"]+vals["choice_cost"], actual,
                               rtol=2.e-9, atol=1.e-13)
    return torch.stack([vals[k] for k in KEYS+RATES+("signal",)], 1)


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
    fp=root/"fore56a"
    pilot=root/"pilot56a"
    orders=root/"orders56a"
    s,orders_doc,m=hr.require(fp,orders,root/"split56a",seal,lock,split,DESIGN)
    guide=orders_doc["runs"][slot]
    effects=[]
    files={}
    for tick in CLOCKS:
        net,doc=reader(root,"FieldStep",slot,tick)
        assert guide["reader"]["FieldStep"]["file"]==doc["file"]
        for p,nunit in zip(PANELS,UNITS):
            info=m["panels"][p]
            a,b,key=hf.inputs(pilot,root/"extra56a",p,DESIGN)
            assert key==info["extra"]
            v=torch.from_numpy(hf.packets(a,b)).cuda()
            q=torch.cat([extract(net,t)for t in v.split(768)]).reshape(3,len(a[0]),N,WIDTH)
            z=hf.file(fp,slot,tick,"FieldStep",p,DESIGN)
            assert ar.stamp(z)==s["files"][z.relative_to(fp).as_posix()]
            truth=torch.from_numpy(np.load(z,allow_pickle=False)).cuda()
            torch.testing.assert_close(q[:,:,:,:16],truth,atol=1.e-8,rtol=1.e-5)
            choices=ar.load(orders/tick/str(slot)/(p+".npz"),guide["stage"][tick]["files"][p])
            ans=ar.load(root/"answer56a"/(p+".npz"),info["answer"])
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
    v["span_change"]=v["line"]-v["span"]
    v["hull_change"]=v["line"]-v["hull"]
    v["error_avoided"]=v["initial"]-v["actual"]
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
    out=home/"span56a"
    if op=="collect":collect(out,seal)
    else:run(home,out,int(op),split,lock,seal)
