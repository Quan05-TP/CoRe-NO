"""Run CPU diagnostics into new directories. This never launches GPU training."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import os


def run(work,run_dir,out):
    if out.exists() or run_dir.exists():
        raise FileExistsError("provide two new directories")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="")
    def call(stage,*args,capture=False):
        r = subprocess.run([sys.executable,"-B","-m","resolve."+stage,*map(str,args)],
                           env=env,check=True,stdout=subprocess.PIPE if capture else None)
        if capture:
            (out/(stage+".json")).write_bytes((json.dumps(json.loads(r.stdout),indent=2)+"\n").encode())
    call("replay",work,run_dir,out)
    call("calibrate",work,run_dir,out)
    call("twins",capture=True)
    call("design",capture=True)
    for stage in ("placement","policy","linear"):
        call(stage,work,out)
    call("value",out/"value.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("work","run_dir","out"):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
