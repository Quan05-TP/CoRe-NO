"""Paired, externally commanded conjugate heat transfer with zero target probes.

Run with python -m zero423.cht.generate --root DATA --device cuda
or torchrun --standalone --nproc-per-node=4 -m zero423.cht.generate ...
"""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

if "." in (__package__ or ""):
    from ..other_data import digest, publish, require, save_split
else:
    from other_data import digest, publish, require, save_split
from .physics import Coupled


def cases(smoke=False):
    n = [4, 2, 1, 1] if smoke else [160, 32, 32, 32]
    names = ["train", "val", "test-id", "test-ood"]
    offsets = [0, 1000, 2000, 3000]
    for name, count, off in zip(names, n, offsets):
        for i in range(count):
            family = f"{name}-{i:03d}"
            # Smoke and production never share an initial seed.
            yield family, (720000 if smoke else 820000) + off + i


def forcing(seed, ood):
    """Two power programs per system. Shift material, center and frequency OOD."""
    rng = np.random.default_rng(seed+2**20)
    ra = float(rng.choice([1.e6, 3.e6, 1.e7]))
    material = [(.5, 2., 2., .75), (1., 1., 1., 1.)][int(rng.integers(2))]
    if ood:
        material = (2.5, .8, .7, 1.5)
    # Disjoint even/odd peak strips, disjoint temporal frequencies.
    centers = 2*rng.integers(0, 4, size=(2,2)) + int(ood)
    centers[1] = (centers[0]+rng.choice([2,4,6], size=2)) % 8
    omega = rng.uniform(1.6,2.5) if ood else rng.uniform(.25,1.2)
    phase = rng.uniform(0,2*math.pi,size=2)
    amplitude = rng.uniform(.07,.16,size=2)
    t = (np.arange(8)+.5)/8
    modulation = .6+.4*np.cos(2*math.pi*omega*t[:,None]+phase)
    offset = (np.arange(8)-centers[...,None]+4)%8-4
    envelope = np.exp(-.5*(offset/.85)**2)
    # Same total heat and temporal envelope. Spatial redistribution differs.
    commands = envelope[:,None,:,:]*(amplitude*modulation)[None,:,:,None]
    np.testing.assert_allclose(commands[0].sum(-1),commands[1].sum(-1),atol=1e-12)
    return ra, material, commands


def locations(n):
    z,x = np.meshgrid((np.arange(n)+.5)/n,(np.arange(2*n)+.5)/(2*n),indexing="ij")
    return np.stack((x,z),-1).reshape(-1,2).astype("f4")


def sensor_indices():
    # Eight rows, leaving the central quarter permanently unlabeled.
    rows = [2,5,8,11,20,23,26,29]
    return (np.array(rows)[:,None]*64 + np.arange(4,64,8)[None,:]).ravel()


def restrict(field, n):
    s=field.size(-2)//n
    require(s>=1 and field.size(-2)==n*s and field.size(-1)==2*n*s, "bad scale")
    return F.avg_pool2d(field, kernel_size=s).reshape(-1,1)


def make_tokens(commands, response, ra, material):
    # Columns 0,1 encode the lateral center and side (bottom=0 or top=1).
    # Last column alone is the actual measured response.
    tokens=np.zeros((8,2,8,10),dtype="f4")
    tokens[...,0]=(np.arange(8)+.5)/8
    tokens[...,1]=np.arange(2)[None,:,None]
    tokens[...,2]=np.arange(8)[:,None,None]/8
    tokens[...,3]=math.log10(ra)
    tokens[...,4:8]=material
    tokens[...,8]=commands
    tokens[...,9]=response.reshape(8,2,8)
    return tokens.reshape(128,10)


@torch.no_grad()
def integrate(family, seed, h, dt, device, sparse=True):
    ra, material, commands = forcing(seed, "ood" in family)
    solver=Coupled(h,ra,material[:2],material[2:],device)
    eq,v=solver.initial(seed,False)
    rate,acc,_,_=solver.rhs(eq,v)
    require(max(float(rate.abs().max()),float(acc.abs().max()))<5e-10,
            "stationary conduction audit failed")
    temp, vel = solver.initial(seed)
    start=float(solver.energy(temp))
    pre=[]
    warm_heat=0.
    maxerr=0.
    steps=0
    for _ in range(8):
        pre.append(solver.solid_observations(temp))
        temp,vel,res,inc,count,_ = solver.step(temp,vel,dt)
        maxerr=max(maxerr,res)
        warm_heat+=inc
        steps+=count
    pre=torch.stack(pre).cpu().numpy()
    require(abs(float(solver.energy(temp))-start-warm_heat)<1e-10, "warmup heat")
    first_temp,first_vel=temp,vel
    p=solver.plate
    def fluid_profile(t):
        return t[0,0,solver.region,0].mean(-1)
    initial_profile=fluid_profile(first_temp)
    result=[]
    for plan in commands:
        temp,vel=first_temp.clone(),first_vel.clone()
        responses=[]
        net=0.
        flux=solver.k.new_zeros(h+1)
        for frame in plan:
            # Temperature is measured BEFORE the current drive interval.
            responses.append(solver.solid_observations(temp))
            solver.set_drive(frame)
            temp,vel,res,inc,count,transport=solver.step(temp,vel,dt)
            require(torch.isfinite(temp).all().item() and torch.isfinite(vel).all().item(),
                    "non-finite solution")
            maxerr=max(maxerr,res)
            net+=inc
            steps+=count
            flux+=transport[p:p+h+1]
        residual=abs(float(solver.energy(temp))-start-warm_heat-net)
        closure=(fluid_profile(temp)-initial_profile)/h + flux.diff(dim=-1)
        maxerr=max(maxerr,residual,float(closure.abs().max()))
        require(maxerr<1e-10, f"energy budget violated {maxerr:g}")
        solid=torch.stack(responses).cpu().numpy()
        item={"x":make_tokens(plan,solid,ra,material)}
        fluid=temp[:,:,solver.region,0,:]
        coarse=restrict(fluid,32)
        if sparse:
            # No dense source fields, pre-drive profiles or flux traces on disk.
            item["y"]=coarse[sensor_indices()].cpu().numpy()
        else:
            item["y"]=coarse.cpu().numpy()
            item["pre"]=make_tokens(plan,pre,ra,material)
            item["transport"]=flux.cpu().numpy()
            item["initial_profile"]=initial_profile.cpu().numpy()
            for factor in [2,4]:
                if h>=32*factor:
                    item[f"y{factor}"]=restrict(fluid,32*factor).cpu().numpy()
        result.append(item)
    rows={k:np.stack([r[k] for r in result]) for k in result[0]}
    require(np.array_equal(rows["x"][0,:16,-1],rows["x"][1,:16,-1]),"initial observations differ")
    require(not np.array_equal(rows["x"][0,:,-2],rows["x"][1,:,-2]),"identical control")
    return rows, dict(steps=steps, heat_error=maxerr)


def generate_case(folder, family, seed, config, device):
    start=time.monotonic()
    dst=folder/(family+".npz")
    meta=folder/(family+".json")
    if meta.is_file():
        r=json.loads(meta.read_text("utf8"))
        require(r["seed"]==seed and r["config"]==config and r["sha256"]==digest(dst),
                f"corrupt or incompatible cached CH pair: {family}")
        return
    h=config["height"]
    dt=config["dt"]
    sparse=not family.startswith("test")
    rows,stats=integrate(family,seed,h,dt,device,sparse)
    # Additional resolution check uses independent integration from the same
    # dimensional initialization, never interpolating coarse data as truth.
    if not sparse and int(family[-3:])<config["refine_pairs_per_test_stratum"]:
        fine,check=integrate(family,seed,2*h,dt,device,sparse=False)
        rows["refined_coarse"]=fine["y"]
        stats["refined_energy_error"]=check["heat_error"]
        stats["refined_steps"]=check["steps"]
    tmp=dst.with_suffix(f".part-{os.getpid()}")
    with tmp.open("wb") as f:
        np.savez(f,**rows)
    tmp.replace(dst)
    stats.update(family=family,seed=seed,config=config,sha256=digest(dst),
                 seconds=time.monotonic()-start)
    tmp.write_text(json.dumps(stats, allow_nan=False, indent=2)+"\n",encoding="utf8")
    tmp.replace(meta)
    print(f"CH {family} {stats['seconds']:.2f}s {stats['steps']} substeps",flush=True)


def merge(folder,cache,config):
    names=list(cases(config["smoke"]))
    splits={}
    total_steps=0
    maxerr=0.
    propagation={}
    for split in ["train","val","test"]:
        rows=[]
        groups=[]
        for family,seed in names:
            if not family.startswith(split):
                continue
            path=cache/(family+".npz")
            r=json.loads(path.with_suffix(".json").read_text("utf8"))
            require(r["seed"]==seed and r["config"]==config and r["sha256"]==digest(path),
                    "invalid or stale pair")
            maxerr=max(maxerr,r["heat_error"],r.get("refined_energy_error",0.))
            total_steps+=r["steps"]+r.get("refined_steps",0)
            with np.load(path,allow_pickle=False) as f:
                rows.append({k:f[k] for k in f.files})
            groups.extend([family,family])
        def take(key):
            return np.concatenate([d[key] for d in rows],axis=0)
        x,y=take("x"),take("y")
        q=locations(32)
        if split!="test":
            require(all(set(d)=={"x","y"} for d in rows), "source metadata leakage")
            q=q[sensor_indices()]
        if split=="train":
            # Inspect the exact source-label precision provided to the learner.
            # No dense field or hidden target contributes to this gate.
            def differences(a):
                h=a.astype("f4").astype(float)
                return np.mean((h[::2]-h[1::2])**2,axis=1)**.5
            solid=differences(x[...,-1])
            visible=differences(y[...,-1])
            floor=1.e-8 if config["smoke"] else 1.e-6
            propagation=dict(solid_pair_median=float(np.median(solid)),
                             visible_fluid_pair_median=float(np.median(visible)),
                             visible_fluid_pair_min=float(np.min(visible)),
                             source_rms_floor=floor)
            print("CH training-pair propagation",json.dumps(propagation),flush=True)
            require(min(np.median(visible),np.median(solid))>floor,
                    "drive did not propagate to visible labels; review preheat and interval")
        splits[split]=save_split(folder,split,x,q,y,groups)
        if split=="test":
            pre=take("pre")
            require(np.array_equal(pre[::2,:,-1],pre[1::2,:,-1]),"intervention leakage")
            splits["test_pre"]=save_split(folder,"test_pre",pre,q,y,groups)
            for factor in [2,4]:
                if f"y{factor}" in rows[0]:
                    key=f"test_{factor}x"
                    fine=take(f"y{factor}")
                    down=fine.reshape(len(x),32,factor,64,factor).mean((2,4)).reshape(y.shape)
                    np.testing.assert_allclose(y,down,rtol=1e-11,atol=1e-12)
                    splits[key]=save_split(folder,key,x,locations(32*factor),fine,groups)
            # This diagnostics file is reserved to the independent test scorer.
            ids=[i for i,d in enumerate(rows) if "refined_coarse" in d]
            extra={}
            if ids:
                extra={"refinement_case_rows":np.asarray([[2*i,2*i+1] for i in ids]),
                       "refined_coarse":np.concatenate([rows[i]["refined_coarse"] for i in ids])}
            diag=folder/"test_transport.npz"
            np.savez(diag,integrated_flux=take("transport"),
                     initial_profile=take("initial_profile"),group=groups,**extra)
    return dict(smoke=config["smoke"],splits=splits,scenario=config,propagation=propagation,
                initial_families=len(names),sources_per_case=64,
                input_columns=["x","side","command_fraction","log10_ra","k_bottom","k_top",
                               "capacity_bottom","capacity_top","command","solid_T"],
                total_integrator_substeps=total_steps,max_heat_residual=maxerr,
                test_transport_sha256=digest(diag),group_protocol="two paired commands per initial seed, disjoint splits")


def run(root,device,smoke=False,rank=0,world=1):
    require(0<=rank<world,"invalid rank")
    here=Path(__file__).parent
    config={"smoke":smoke,"height":32 if smoke else 128,
            "dt":.02 if smoke else .1,"refine_pairs_per_test_stratum":0 if smoke else 4,
            "generator_sha256":digest(__file__),"physics_sha256":digest(here/"physics.py")}
    root=Path(root)
    cache=root/(".cht-cache-"+hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:16])
    cache.mkdir(exist_ok=True,parents=True)
    published=root/"CH"
    if published.exists():
        meta=json.loads((published/"provenance.json").read_text("utf8"))
        require(meta.get("scenario")==config,"refusing to overwrite a different CH configuration")
        for name,info in meta["splits"].items():
            require(digest(published/(name+".npz"))==info["sha256"],"CH view checksum mismatch")
        require(digest(published/"test_transport.npz")==meta["test_transport_sha256"], "CH diagnostic checksum mismatch")
        return
    for family,seed in list(cases(smoke))[rank::world]:
        generate_case(cache,family,seed,config,device)
    if world>1:
        torch.distributed.barrier()
    if rank==0:
        publish(root,"CH",lambda out:merge(out,cache,config))
    if world>1:
        torch.distributed.barrier()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(1)
    world=int(os.environ.get("WORLD_SIZE","1"))
    rank=int(os.environ.get("RANK","0"))
    device=args.device
    if device=="cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK","0")))
    if world>1:
        torch.distributed.init_process_group("gloo",timeout=datetime.timedelta(hours=24))
    try:
        run(args.root,device,args.smoke,rank,world)
    finally:
        if world>1:
            torch.distributed.destroy_process_group()


if __name__=="__main__":
    main()
