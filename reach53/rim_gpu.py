"""One guarded process per A800. Source construction and scoring stay on GPFS."""
import sys
import time
from pathlib import Path
import torch
from .evaluate import await_fit
from .budget import configure
from . import archive
from .rim_source import shard
from .rim_screen import train,export,order,SEEDS,ARMS
from .rim_invert import PANELS


def wait(all_files,deadline=1800):
    end=time.monotonic()+deadline
    while any(not f.is_file()for f in all_files):
        if time.monotonic()>=end:raise TimeoutError(str([p.name for p in all_files if not p.exists()]))
        time.sleep(2.)


def prep(root,slot):
    assert len(ARMS)==8 and slot in range(8)
    assert all(sorted(order(s))==sorted(ARMS)for s in SEEDS)
    for name in PANELS:
        p=root/"panels"/(name+".json")
        assert archive.get(p)["data"]==archive.stamp(p.with_suffix(".npz"))
    print("inputs",slot,flush=True)


def run(root,slot,prior):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=27000)
    torch.cuda.set_per_process_memory_fraction(.39)
    prep(root,slot)
    f=shard(root/"source",slot)
    print("generated",slot,archive.stamp(f),flush=True)
    wait([root/"source"/f"rows0_{j}.json"for j in range(8)],27000)
    train(root,slot)
    print("end",slot,flush=True)


def report(root,out):
    for i in range(8):await_fit(root/f"lane{i}.log",i,timeout=27000)
    export(root,out)
    a=archive.get(out/"learned.json")
    assert len(a["runs"])==32
    meta=dict(device=torch.cuda.get_device_name(),hardware="A800",label="development",
              files={f.name:archive.stamp(f)for f in (out/"learned.json",out/"learned.csv")})
    archive.put(out/"run.json",meta)
    print("verified",len(a["runs"]),a["source"],meta["files"],flush=True)


if __name__=="__main__":
    if sys.argv[2]=="report":report(Path(sys.argv[1]),Path(sys.argv[3]))
    else:run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
