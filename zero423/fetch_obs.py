"""Fetch and compile the three real PDE-OBS views with bounded concurrency.

The cache is restartable. Already published views are verified before skipping.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from other_data import OBS_REV, OBS_VIEWS, digest, require


def log(*items):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *items, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--workers",type=int,default=3,choices=(1,2,3))
    p.add_argument("--confirm",action="store_true")
    args = p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    raw=args.root/"raw-obs"
    env={**os.environ,"MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"}
    failed=[]
    for task in OBS_VIEWS:
        dest=args.root/task
        if dest.is_dir():
            d=json.loads((dest/"provenance.json").read_text(encoding="utf8"))
            require(d["revision"]==OBS_REV and not d["diagnostic"] and d["task"]==task, "unexpected release")
            require(not args.confirm or "confirm" in d["splits"], "requested confirmation split absent")
            for view,stats in d["splits"].items():
                require(digest(dest/(view+".npz"))==stats["sha256"],"invalid published split")
            for name,signature in d["views"].items():
                require(digest(dest/name)==signature,"invalid test mask")
            log(task,"already compiled and verified")
            continue
        require(shutil.disk_usage(args.root).free>10_000_000_000, "insufficient free space")
        cmd = [sys.executable,"-u","-B",str(Path(__file__).with_name("other_data.py")),
               "--raw",str(raw),"--out",str(args.root),task,"--download","--workers",str(args.workers)]
        if args.confirm:
            cmd.append("--confirm")
        for attempt in range(3):
            log(task,"attempt",attempt+1)
            status = subprocess.run(cmd, env=env).returncode
            if status==0:
                log(task,"published")
                break
            if attempt<2:
                time.sleep(30)
        else:
            failed.append(task)
    log("failed:", failed)
    return 1 if failed else 0


if __name__=="__main__":
    sys.exit(main())
