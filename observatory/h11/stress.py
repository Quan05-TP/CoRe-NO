"""Independent synthetic stress tests for H11. No external data or weights."""
import argparse
import csv
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
import torch
from observatory import inputs
from observatory.calibrate import CENTER
from pathway.train import objective
from . import model, policy, prepare

SPEED = .75
SQ = np.indices((10,10)).reshape(2,-1).T+5
GRID = np.indices((20,20)).reshape(2,-1).T
NOISE = (.025, .10, .25, .50, 1., 2., 4.)


def modes(rng, shape):
    angle = rng.uniform(-np.pi, np.pi, shape)
    radius = rng.uniform(.2, 1.45, shape)
    return radius[..., None]*np.stack((np.sin(angle), np.cos(angle)), -1), rng.uniform(-np.pi, np.pi, shape)


def waves(seed, n, speed=SPEED):
    """Random real solutions on free space, evaluated only at the needed times."""
    rng = np.random.default_rng(seed)
    k, phase = modes(rng, (n, 8))
    amp = rng.normal(size=phase.shape)
    amp *= np.sqrt(2/(amp**2).sum(-1, keepdims=True))
    spatial = k @ GRID.T + phase[...,None]
    omega = speed*np.linalg.norm(k, axis=-1, keepdims=True)
    frames = np.stack([(amp[...,None]*np.cos(spatial-t*omega)).sum(1)
                       for t in range(7)], 1).reshape(n,7,20,20)
    return frames[:,:5], frames[:,5:,5:15,5:15].reshape(n,2,100)


def hidden(layouts, seed=379, size=.6):
    """One wave in the null space of every available measurement block."""
    union = np.unique(layouts.reshape(-1,2), axis=0)
    k, phase = modes(np.random.default_rng(seed), (512,))
    w = SPEED*np.linalg.norm(k,axis=-1)
    def basis(sites, times):
        return np.cos((sites@k.T)[None] + phase - np.asarray(times)[:,None,None]*w)
    a = basis(union, range(5)).reshape(-1,len(w))
    _,s,vh = np.linalg.svd(a, full_matrices=True)
    null = vh[len(a):].T
    b = basis(SQ,[5,6])
    d = (b[1]-b[0])[CENTER]
    # The leading singular vector maximizes the hidden change at unit coefficient norm.
    _,sv,v = np.linalg.svd(d@null, full_matrices=False)
    coef = null@v[0]*(size*np.sqrt(len(CENTER))/sv[0])
    all_frames = basis(GRID,range(7))@coef
    delta = b@coef
    info = dict(sites=len(union), rows=len(a), waves=len(w), min_singular=s[-1],
                max_obs_residual=np.abs(a@coef).max(), field_rms=np.mean(all_frames**2)**.5,
                half_gap_rms=np.mean((d@coef)**2)**.5, coefficient_norm=np.linalg.norm(coef))
    if info["max_obs_residual"] > 1.e-10 or not np.isclose(info["half_gap_rms"],size):
        raise AssertionError("hidden wave construction")
    return delta,info


def corrupt(z, rng):
    """Station faults after acquisition. The layout never signals the fault."""
    diff = z[:,-1]-z[:,-2]
    rev = z.copy()
    rev[:,-1] -= 2*diff
    yield "reverse",rev
    direction = rng.normal(size=diff.shape)
    direction /= np.mean(direction**2,-1,keepdims=True)**.5
    scale = np.mean(z**2,(1,2))[:,None]**.5
    for level in NOISE:
        bad = z.copy()
        bad[:,-1] += level*scale*direction
        yield "noise_"+str(level),bad


def batch(z, ids, layouts):
    z,mu,sd = prepare.normalize(z)
    prior = np.empty((len(z),2,100),"f4")
    for j in np.unique(ids):
        ix = np.flatnonzero(ids==j)
        xy = layouts[j]
        with inputs.layout(xy):
            prior[ix] = inputs.physical.predict(prepare.grid(z[ix],xy))["SpectralProbe"]
    return z,ids,prior,mu,sd


def data(n):
    x,y = waves(8111,384)
    ref,_ = waves(8112,48)
    p = policy.Policy(np.zeros(len(policy.NAMES)))
    # All generated histories are non-flat. No source-fitted fallback is used.
    train = []
    test = {}
    def active(a):
        return p.acquire(a,"Active")
    for j,xy in enumerate(p.layouts):
        raw = np.concatenate([x,ref])[:,:,xy[:,0],xy[:,1]]
        z,ids,prior,mu,sd = batch(raw,np.full(len(raw),j),p.layouts)
        train.append((z,ids,prior,((y-mu[:384])/sd[:384]).astype("f4")))
    selection = active(ref)[1]
    x,y = waves(8113,n)
    z,ids = active(x)
    test["clean"] = batch(z,ids,p.layouts), y
    for key,bad in corrupt(z,np.random.default_rng(8114)):
        test[key] = batch(bad,ids,p.layouts),y
    fast,v = waves(8113,n,speed=2*SPEED)
    test["double_speed"] = batch(*active(fast),p.layouts),v
    delta,info = hidden(p.layouts)
    return p.layouts,train,selection,test,delta,info


def threshold(x):
    return x.sort().values[int(.9*len(x))].clamp_min(1.e-6)


def auc(score, control):
    diff = score[:,None]-control[None]
    return float(np.mean((diff>0) + .5*(diff==0)))


def summarize(name, seed, scores, clean, error):
    row = dict(case=name,seed=seed,center_rmse=float(error.mean()))
    for key,score in scores.items():
        row[key+"_alarm"] = float(np.mean(score>1))
        row[key+"_median"] = float(np.median(score))
        row[key+"_auc"] = auc(score,clean[key])
    quiet = (scores["support"]<=1)&(scores["probe"]<=1)
    row["both_quiet"] = float(quiet.mean())
    row["quiet_high_error"] = float(np.mean(quiet & (error>=.6)))
    return row


def fit(layouts, train, seed, steps, device):
    torch.manual_seed(seed)
    m = model.Reader("full",layouts.copy()).to(device)
    opt = torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.0005)
    pool = [torch.cat([a[:384] for a in col]) for col in zip(*train)]
    gen = torch.Generator(device=device).manual_seed(104+seed)
    for _ in range(steps):
        ids = torch.randint(len(pool[0]),(32,),device=device,generator=gen)
        z,j,prior,y = (t.index_select(0,ids) for t in pool)
        opt.zero_grad(set_to_none=True)
        loss = objective(m(z,j,prior),y)
        loss.backward()
        opt.step()
    return m.eval()


@torch.no_grad()
def measure(m, train, selection, test, delta, seed):
    ref = [torch.stack(a)[selection,384+torch.arange(len(selection),device=selection.device)]
           for a in list(zip(*train))[:3]]
    def probe(z,j,prior):
        return m.body.diagnostics(z,m.layouts[j],prior)["mismatch"]
    cut = threshold(probe(*ref))
    templates = [model.features(z,prior) for z,_,prior,_ in train]
    rows = []
    for name,((z,ids,prior,mu,sd),y) in test.items():
        features = model.features(z,prior)
        ratio = torch.empty(len(z),device=z.device)
        for j,f in enumerate(templates):
            where = ids==j
            if where.any():
                ratio[where] = model.support(f[:384],f[384:],features[where])
        score = dict(support=ratio.cpu().numpy(),probe=(probe(z,ids,prior)/cut).cpu().numpy())
        if name=="clean":
            clean = score
        u = model.guarded(m(z,ids,prior),prior,ratio).cpu().numpy()*sd+mu
        def rmse(target):
            v = (u-target)[:,:,CENTER]
            return np.mean((v[:,1]-v[:,0])**2,-1)**.5
        rows.append(summarize(name,seed,score,clean,rmse(y)))
        if name=="clean":
            # Reuse exactly the same observations, eliminating round-off in the null space.
            plus,minus = rmse(y+delta),rmse(y-delta)
            if np.min(.5*(plus+minus)) < .6-1.e-9:
                raise AssertionError("twins violate the triangle inequality")
            rows.extend(summarize(key,seed,score,clean,error)
                        for key,error in (("hidden_plus",plus),("hidden_minus",minus)))
    return rows,cut.item()


def run(out, device, steps=128, n=192, seeds=(0,1,2)):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    layouts,train,selection,test,delta,extra = data(n)
    def tensor(a):
        return torch.as_tensor(a,device=device)
    train = [tuple(map(tensor,col)) for col in train]
    test = {key:((*map(tensor,data[:3]),*data[3:]),y) for key,(data,y) in test.items()}
    rows,cuts = [],[]
    for seed in seeds:
        net = fit(layouts,train,seed,steps,device)
        scores,cut = measure(net,train,tensor(selection),test,delta,seed)
        rows.extend(scores)
        cuts.append(cut)
        print("synthetic seed",seed,"probe threshold",cut,flush=True)
    mean = {k:{metric:float(np.mean([r[metric] for r in rows if r["case"]==k]))
               for metric in list(rows[0])[2:]} for k in dict.fromkeys(r["case"] for r in rows)}
    report = dict(scope="synthetic only, separately fitted weights",device=device,
                  torch=torch.__version__,numpy=np.__version__,n=n,steps=steps,seeds=seeds,
                  train=384,selection=48,null_test=extra,probe_thresholds=cuts,mean=mean)
    payload = json.dumps(report,indent=2,allow_nan=False)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"stress.csv").open("w",newline="",encoding="utf-8") as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    (out/"stress.json").write_text(payload+"\n",encoding="utf-8")
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out",type=Path)
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda" if torch.cuda.is_available() else "cpu")
    args = cli.parse_args()
    run(args.out,args.device)
