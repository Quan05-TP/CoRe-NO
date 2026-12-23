"""One command per independent publication gate, with multi-host slots.

Example: python -m observatory.h22.pipeline selection SIM RUN STOCK --devices 1
Use separate invocations for selection, forecasts and scoring. On two
hosts use prepare-*, eight slots, then finish-* once. Both hosts must
mount the same storage and have identical software and devices.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

JOBS=("selection","forecasts","score","prepare-selection","prepare-forecasts",
      "slot-selection","slot-forecasts","finish-selection","finish-forecasts","status")

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("job",choices=JOBS)
    p.add_argument("sim",type=Path)
    p.add_argument("root",type=Path)
    p.add_argument("pin",type=str)
    p.add_argument("--output",type=Path)
    p.add_argument("--devices",type=int,choices=(1,8),default=1)
    p.add_argument("--slot",type=int,choices=range(8))
    return p

def stock(root):
    from .compare import NEURAL,MODES,SEEDS,M
    from .select import SCREEN,B
    def count(folder):return len(list((root/folder).glob("*.json")))
    print("development",count("dev"),len(B.XSEEDS)*len(MODES)*len(SCREEN),
        "full",count("trial"),len(NEURAL)*len(MODES)*len(SEEDS),
        "kernels",count("analytic"),len(MODES)*len(M.ANALYTIC),
        "sealed",(root/"seal.json").is_file(),flush=True)

def workers(args):
    ids=os.environ.get("CUDA_VISIBLE_DEVICES",",".join(map(str,range(args.devices)))).split(",")
    if args.devices==1:ids=ids[:1]
    if len(set(ids))!=args.devices or len(ids)!=args.devices or any(not a.strip()for a in ids):
        raise ValueError("distinct GPU identifiers required")
    logs=args.root.parent/(args.root.name+".slots")
    logs.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for i,gpu in enumerate(ids):
        cmd=[sys.executable,"-Bu","-m","observatory.h22.pipeline","slot-"+args.job,
             str(args.sim),str(args.root),args.pin,"--devices",str(args.devices),"--slot",str(i)]
        with (logs/(args.job+"."+str(i)+".log")).open("ab")as f:
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
            jobs.append(subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env))
    codes=[j.wait()for j in jobs]
    if any(codes):raise RuntimeError(("failed slots",codes,str(logs)))

def main(args):
    if args.job=="status":return stock(args.root)
    if len(args.pin)!=64 or any(v not in "0123456789abcdef"for v in args.pin):raise ValueError("SHA")
    if (args.slot is not None)!=args.job.startswith("slot-"):raise ValueError("slot")
    if (args.output is not None)!=(args.job=="score"):raise ValueError("score output only")
    if args.job in ("selection","forecasts"):
        # Keep imports out of the supervisor so a local run has only one
        # CUDA context. Propagate failure before the next publication gate.
        common=[str(args.sim),str(args.root),args.pin,"--devices",str(args.devices)]
        call=lambda job:subprocess.run([sys.executable,"-Bu","-m",
                "observatory.h22.pipeline",job,*common],check=True)
        call("prepare-"+args.job)
        if args.devices==1:
            env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
            subprocess.run([sys.executable,"-Bu","-m","observatory.h22.pipeline",
                            "slot-"+args.job,*common,"--slot","0"],check=True,env=env)
        else:workers(args)
        call("finish-"+args.job)
        return
    import torch
    torch.set_num_threads(1)
    root,sim,pin,count=args.root,args.sim,args.pin,args.devices
    from . import select,run,shards,lock
    if args.job=="score":
        from . import tournament,channel,recover,direction,decisions,sensitivity,pairbound
        output=args.output
        if output.exists()and any(output.iterdir()):raise ValueError("output must be empty")
        tournament.score(root,pin,output,sim)
        tournament.replay(output)
        for module in (direction,recover,decisions,channel,sensitivity,pairbound):module.score(root,pin,output,sim)
        return
    if args.job=="prepare-selection":select.prepare(sim,root,pin,count)
    elif args.job=="prepare-forecasts":
        import json
        doc=json.loads((root/"nomination.json").read_bytes())
        if doc["slots"]!=count:raise ValueError("allocation")
        run.prepare(sim,root,pin)
    elif args.job=="finish-selection":select.finish(root,pin,count)
    elif args.job=="finish-forecasts":
        shards.allocation(root/"allocation.json",count)
        lock.seal(root,pin)
    else:
        slot=args.slot
        shards.validate(slot,count)
        if torch.cuda.device_count()!=1 and count!=1:raise ValueError("isolate each worker to one GPU")
        with shards.exclusive(root,slot),torch.cuda.stream(torch.cuda.Stream()):
            fn=select.run_part if args.job=="slot-selection"else run.run_part
            fn(sim,root,pin,slot,count)

if __name__=="__main__":main(parser().parse_args())
