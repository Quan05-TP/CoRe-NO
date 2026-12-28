"""Run both frozen evaluation tracks on a single GPU after all its fits."""
from pathlib import Path
import sys
import time
import torch
from .budget import configure,purge
from . import protocol as p
from .predict import evaluate
from .acquire import commit,replay


def await_fit(path,slot,timeout=21600):
    t=time.monotonic()+timeout
    while time.monotonic()<t:
        if path.is_file():
            x=path.read_text().splitlines()
            if f"end {slot}" in x:return
            if any(y.startswith("Traceback (") for y in x):
                raise RuntimeError(("previous fit incomplete",str(path)))
        time.sleep(4.)
    raise TimeoutError(path)


def run(dest,slot,trained,inputs,base,more,active):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    print("waiting",slot,trained,flush=True)
    await_fit(trained/f"lane{slot}.log",slot)
    # No predictions from an incomplete lane, even if an older stage
    # wrote to its log but a process was interrupted before checkpointing.
    for name in p.NEURAL:
        root=base if name in p.SEARCH else more
        assert (root/"models"/f"{name}_{slot}.json").is_file()
    print("orders first",slot,flush=True)
    commit(active,slot,inputs,trained,"cuda")
    purge()
    print("fields",slot,flush=True)
    evaluate(dest,slot,inputs,base,more)
    purge()
    print("purchases",slot,flush=True)
    replay(active,slot,inputs,base,"cuda")
    print("end",slot,flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("checks require assertions enabled")
    run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
