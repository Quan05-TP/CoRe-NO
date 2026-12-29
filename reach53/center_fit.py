"""Eight protected-pooling and objective controls on unchanged H53 banks."""
import sys
from pathlib import Path
import torch
from .center_plan import ARMS
from .budget import configure
from .evaluate import await_fit
from .schedule import compare,train


def run(dest,slot,prior,base):
    configure()
    assert torch.cuda.device_count()==1 and "A800" in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=27000)
    compare(dest,slot,ARMS,source=base)
    train(dest,slot,ARMS,source=base)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),*map(Path,sys.argv[3:]))
