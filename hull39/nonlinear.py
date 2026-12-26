"""Nonlinear witness audit. Replay rotations in a hidden velocity plane.

Use fixed source starts only. All layouts and perturbation choices use
source derivatives before nonlinear replay. This is a stress test of a
specified finite response class, never a trained forecast assessment.
"""
import csv,io
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from resolve31 import velocity_pairs as V,replay_pairs as R
from escape30 import curriculum
from . import plane as P,action

LEVEL=(.01,.03,.07,.12,.18)
NAMES=("fixed","replace2","replace3")


def schedules(folder,equal=False):
    with (folder/"redesign.csv").open("r")as f:
        rows=list(csv.DictReader(f))
    plans={"fixed":P.FIXED}
    for rate,name in zip((.1,.5),NAMES[1:]):
        a=[np.array(r["schedule"].split(),int)for r in rows
           if r["retain"]=="16" and float(r["floor"])==rate]
        assert len(a)==40 and len(a[0])==75 and all(np.array_equal(v,a[0])for v in a)
        plans[name]=a[0]
    if equal:
        with (folder/'equal.csv').open('r')as f:
            rows=list(csv.DictReader(f))
        for level,key in ((.1,'equal4'),(.5,'equal8')):
            a=[np.array(r['schedule'].split(),int)for r in rows if float(r['floor'])==level]
            assert len(a)==40 and len(a[0])==75 and all(np.array_equal(v,a[0])for v in a)
            plans[key]=a[0]
    return plans


def directions(h,b,ids):
    _,s,v=np.linalg.svd(h[ids],full_matrices=True)
    ker=v[int((s>s[0]*1.e-11).sum()):].T
    u,t,w=np.linalg.svd(b@ker,full_matrices=False)
    assert min(t[:2])>1.e-8
    row=P.PHASES@(ker@w[:2].T*(t[1]/t[:2])).T
    x,y,k=P.plane(h,b,ids)
    np.testing.assert_allclose(row@b.T,y,atol=1.e-10)
    assert np.max(np.linalg.norm(row,axis=1))<=1.+1.e-10
    return row


def rotate(sim,coeff):
    perturb=sim.relative(coeff.reshape(-1,sim.n))
    scale=sim.s.real(perturb).square().mean((1,2,3,4)).sqrt()/sim.scale
    np.testing.assert_allclose(scale.cpu().numpy(),
         np.linalg.norm(coeff.reshape(-1,sim.n),axis=1)/sim.scale,atol=2.e-7)
    origin=sim.origin[None].expand(len(perturb),-1,-1,-1,-1).clone()
    origin[:,:3]+=perturb
    assert torch.equal(origin[:,3],origin[:1,3].expand_as(origin[:,3]))
    file=io.BytesIO()
    np.savez(file,q=origin.cpu().numpy(),delta=sim.step*sim.stride,
             step=sim.step,side=sim.dim[0],height=sim.dim[1])
    return file


def report(temp):
    # Read the same pair of temperature planes for all directions.
    i,j,t=P.GRID.T
    x=temp[:,:,4+t,i,j]
    y=(temp[:,:,6]-temp[:,:,5])[:,:,8:12,8:12].reshape(len(temp),2,16)
    return x,y


def replay(sim,coeff,factor):
    # Avoid the paired-view reshaping in R.Replay.run. Keep both views.
    start=rotate(sim,coeff)
    start.seek(0)
    engine=R.Replay(start,factor)
    engine.value.copy_(engine.wall(engine.value))
    original=engine.value.clone()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):engine.update()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):engine.update()
    engine.value.copy_(original)
    seq=[engine.read()]
    for _ in range(6):
        for _ in range(engine.steps):graph.replay()
        seq.append(engine.read())
    p=torch.stack(seq,2)
    q=engine.value
    div=(q[:,:3]*engine.k).sum(1).abs().amax()/q.abs().amax()
    slip=engine.real(q[:,:3])[...,::engine.h].abs().max()
    assert max(float(div),float(slip))<1.e-9
    assert torch.isfinite(p).all() and p.abs().max()<4.
    assert torch.equal(p[:,:,0],p[:1,:,0].expand_as(p[:,:,0]))
    return p.cpu().numpy()


def groups(yy,base):
    for name,zero in (("Hold",0.),("Base",base),("Center",yy.mean(0))):
        a=yy-zero
        lower=action.relative(a).lo
        pair=min(action.relative(np.delete(a,j,axis=0)).lo for j in range(3))
        yield name,dict(allGain=lower,pairGain=pair,meanRMS=np.sqrt(np.mean(a*a,1)).mean(),
                        gainGap=pair-lower,conflict=int(lower<.1 and pair>=.1))


def collect(values,stamp,view,method,plans):
    x,y=report(values)
    assert len(values)==16
    base=y[0,view]
    for k,amp in enumerate(LEVEL):
        z=x[3*k+1:3*k+4,view]
        r=y[3*k+1:3*k+4,view]
        for reference,s in groups(r,base):
            for name,ids in plans.items():
                half=float(.5*np.ptp(z[:,ids],axis=0).max())
                depth=np.ptp(z[:,ids],axis=0)
                yield dict(**stamp,view="HV"[view],constructed=method,measured=name,
                      level=amp,reference=reference,**s,half=half,
                      common=int(half<=.001),visible=int(np.sum(depth>.002)))


def run(root,dest,indices=(0,1,2,3),factors=(1,2),equal=True):
    torch.set_num_threads(1)
    plans=schedules(dest,equal)
    rows=[]
    with torch.no_grad(),threadpool_limits(1),curriculum.exact():
        for j in indices:
            seed=3233001+239*j
            sim=V.Twins(seed,side=24,h=16,warm=(800,1200,600,1600)[j])
            with np.load(root/"challenge"/f"sensitivity{j}.npz")as f:
                h,b=f["x"],f["y"]
                np.testing.assert_allclose(sim.scale,float(f["scale"]),rtol=1.e-7)
            for name,ids in plans.items():
                for view in (0,1):
                    d=directions(h[view],b[view],ids)
                    z=d[None]*np.array(LEVEL)[:,None,None]*sim.scale
                    coeff=np.vstack([np.zeros((1,sim.n)),z.reshape(-1,sim.n)])
                    initial=sim.fields(coeff,True)
                    for factor in factors:
                        p=replay(sim,coeff,factor)
                        gap=float(np.abs(initial-p).max())
                        assert gap<.008
                        stamp=dict(case=j,seed=seed,refine=factor,precisionGap=gap)
                        rows.extend(collect(p,stamp,view,name,plans))
                    print("source",j,name,view,len(rows),round(gap,7),flush=True)
        P.save(dest/"nonlinear.csv",rows)
    return rows
