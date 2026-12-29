"""Controlled exact waves for the final observation contract.

No natural archive inputs. Integer phase makes support exact. For each
gap compare aligned and independently permuted linear backgrounds while
preserving all background and hidden-template marginals. The latter uses
a balanced Cartesian product. All actions cost 48 measurements.
"""
from pathlib import Path
import itertools
from functools import lru_cache
import sys
import numpy as np
import torch
from .aperture import GAPS, CORE, NAMES, design, COMMON, N
from . import archive as ar
from .budget import configure
from .gradient_train import policies, reader
from .gradient_policy import decide, ORDERS
from .horizon_reduce import rows
from .aperture_fit import CLOCKS
from .evaluate import await_fit

# Dense consists entirely of shared observations. Check all five actions
# that can reveal the sign of a single pulse while the others see zero.
ELIGIBLE = (0, 1, 3, 4, 5)
PER = 12
SCALE = .0625


@lru_cache(None)
def build(g):
    plan = design(g)
    assert tuple(NAMES) == ("Even","Angular","Dense","Back","Long","Old")
    sets = [set(map(tuple,p[COMMON:])) for p in plan]
    unique = tuple(i for i,s in enumerate(sets) if s-set.union(*(sets[:i]+sets[i+1:])))
    assert unique == ELIGIBLE
    xyz = plan[0,:COMMON]
    assert np.linalg.matrix_rank(xyz) == 3
    core = np.asarray(CORE)
    pool = {0:[]}
    for i in ELIGIBLE:
        pool[1<<i] = []
    grid = sorted(itertools.product(range(-20,21),range(-20,21),range(1,30)),
                  key=lambda x:(sum(t*t for t in x),x))
    for a,b,c in grid:
        if c*c>4*(a*a+b*b) or c*c*16<a*a+b*b or np.gcd.reduce([a,b,c])!=1:
            continue
        phi = plan @ np.array([a,b,-c])
        pos = core @ np.array([a,b])
        d = np.unique(np.r_[pos,pos+c])
        d = d[~np.isin(d,phi[0,:COMMON])]
        if not len(d):
            continue
        mask = np.any(phi[:,:,None]==d,axis=1).T @ (1<<np.arange(N))
        for m,v in zip(mask,d):
            if m not in pool or len(pool[m])>=PER:
                continue
            y = (pos==v).astype(int)-(pos+c==v).astype(int)
            if np.ptp(y)==0:
                continue
            pool[m].append((a,b,c,int(v)))
            break
        if min(map(len,pool.values()))==PER:
            break
    assert all(len(t)==PER for t in pool.values()), {k:len(v) for k,v in pool.items()}
    templates = [row for m in pool for row in pool[m]]
    assert len(set(r[:3] for r in templates)) == len(templates)
    idx = np.repeat([-1]+list(ELIGIBLE), PER)
    a,b,c,d = np.array(templates).T
    motion = np.array([a,b,-c]).T
    phase = np.einsum("axu,tu->tax", plan, motion)
    pulse = (phase==d[:,None,None]).astype(float)
    assert not pulse[:,:,:COMMON].any()
    assert np.array_equal(pulse.any(2), idx[:,None]==np.arange(N))
    center = motion[:,:2] @ core.T
    y = (center==d[:,None]).astype(float)-(center+c[:,None]==d[:,None])
    y -= y.mean(1,keepdims=True)
    assert (np.linalg.norm(y,axis=1)>0).all()
    # The background is a linear function of space and time. It has
    # zero second derivatives and is a solution at every wave speed.
    marker = SCALE*phase
    assert len(np.unique(marker[:,0,:COMMON],axis=0))==len(idx)
    assert np.array_equal(marker[:,:,:COMMON], np.repeat(marker[:,0:1,:COMMON],N,axis=1))
    code = [dict(gap=g,option="none" if i<0 else NAMES[i],a=r[0],b=r[1],c=r[2],d=r[3])
            for i,r in zip(idx,templates)]
    return marker, pulse, y, idx, code


def examples(g,kind):
    marker, pulse, y, idx, code = build(g)
    all_ = np.arange(PER,len(idx))
    if kind=="hidden":
        u = v = np.arange(PER)
    elif kind=="shuffled":
        u,v = np.meshgrid(all_,all_,indexing="ij")
        u,v = u.ravel(),v.ravel()
    else:
        assert kind in ("aligned","blank")
        u = v = all_
    bg = marker[v] if kind!="blank" else np.zeros_like(marker[v])
    pilot = bg[:,0,:COMMON]
    assert np.all(pulse[u,:,:COMMON]==0)
    # Correct template lookup by exact pilot equality in the controlled
    # aligned construction. Do not pass the template or response to a net.
    if kind=="aligned":
        assert np.array_equal((pilot[:,None]==marker[None,:,0,:COMMON]).all(-1).argmax(1),u)
    return bg, pulse[u], y[u], idx[u], pilot, code


def loss(net, plan, gap, bg, pulse, y, choice):
    n = len(y)
    x = torch.as_tensor(bg,dtype=torch.float32,device="cuda")
    d = torch.as_tensor(pulse,dtype=torch.float32,device="cuda")
    response = torch.as_tensor(y,dtype=torch.float64,device="cuda")
    a = torch.arange(n,device="cuda")
    result = []
    for k in (1.,-1.):
        packet = torch.cat(((x+k*d)[a,choice],
                            (6*GAPS.index(gap)+choice[:,None]).float(),
                            torch.ones((n,1),device="cuda")),1)
        out = torch.cat([net(z) for z in packet.split(768)]).double()
        out = out-out.mean(1,True)
        result.append((out-k*response).norm(dim=1))
    target = response.norm(dim=1)
    err = (result[0]+result[1])*.5
    miss = torch.as_tensor(plan,device="cuda") != choice
    assert (err[miss]>=target[miss]-1.e-10).all()
    return float(err.sum()/target.sum())


@torch.no_grad()
def run(root,out,slot,sha):
    configure()
    assert ar.stamp(root/"brief59a/decision.json")==sha
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    cases = {(g,k):examples(g,k) for g in GAPS for k in ("aligned","blank","hidden","shuffled")}
    data = []
    for tick in CLOCKS:
        models,prior = policies(root/"value59a",slot,tick)
        net,m = reader(root,"Gradient",slot,tick)
        for (g,k),(bg,pulse,y,idx,pilot,code) in cases.items():
            z = torch.tensor(np.column_stack((pilot,np.full(len(idx),GAPS.index(g)),np.ones(len(idx)))),
                             dtype=torch.float32,device="cuda")
            act,_ = decide(models,z,prior)
            assert torch.isfinite(act).all()
            for j,name in enumerate(ORDERS):
                choice = act[:,j]
                match = choice.cpu().numpy()==idx
                hit = float(match.mean())
                if k=="hidden":
                    assert hit==0
                if k=="blank":
                    assert hit in (0.,.2) and choice.unique().numel()==1
                if k=="shuffled":
                    assert np.all(choice.cpu().numpy().reshape(PER*5,PER*5)==choice[:PER*5].cpu().numpy())
                    assert abs(hit-.2*float((choice!=2).double().mean()))<1.e-12
                w = np.linalg.norm(y,axis=1)
                bound = float(w[~match].sum()/w.sum())
                error = None
                if name in ("Slack","Even"):
                    error = loss(net,idx,g,bg,pulse,y,choice)
                    assert error>=bound-1.e-8
                data.append(dict(tick=tick,slot=slot,gap=g,case=k,method=name,world_pairs=len(idx),
                                 hit=hit,floor=bound,actual=error))
    if slot==0:
        rows(out/"templates.csv",[r for g in GAPS for r in cases[g,"aligned"][-1]])
    rows(out/f"slot{slot}.csv",data)
    print("end",slot,flush=True)


def combine(root,out,sha):
    from .horizon_report import table,grouped
    assert ar.stamp(root/"brief59a/decision.json")==sha
    full = []
    for i in range(8):
        await_fit(out/f"lane{i}.log",i,timeout=620)
        full.extend(table(out,f"slot{i}"))
    assert len(full)==8*2*3*4*len(ORDERS)
    data=[]
    for k,part in grouped(full,("tick","gap","case","method")):
        assert sorted(int(r["slot"])for r in part)==list(range(8))
        vals={}
        for col in ("hit","floor","actual"):
            if part[0][col]!="":
                a = np.array([float(r[col])for r in part])
                vals[col] = a.mean()
                vals["min_"+col] = a.min()
                vals["max_"+col] = a.max()
            else:
                vals[col] = vals["min_"+col] = vals["max_"+col] = None
        data.append(dict(**k,**vals))
    rows(out/"results.csv",data)
    rows(out/"seeds.csv",full)
    ar.put(out/"proof.json",dict(decision=sha, files={k:ar.stamp(out/(k+".csv")) for k in
                                                      ("templates","results","seeds")}))
    print("complete",len(data),ar.stamp(out/"proof.json"),flush=True)


if __name__=="__main__":
    root=Path(sys.argv[1])
    out=root/"pulse59a"
    if sys.argv[2]=="collect":
        combine(root,out,sys.argv[3])
    else:
        run(root,out,int(sys.argv[2]),sys.argv[3])
