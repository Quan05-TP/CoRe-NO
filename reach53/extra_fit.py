"""Additional matched study. Reuse the exact banks of the initial 34 methods."""
from pathlib import Path
import sys
import torch
from .recoverable import TRIALS
from .budget import configure
from .schedule import wait_lane, compare, train


def run(dest,slot,base):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    wait_lane(base,slot)
    compare(dest,slot,TRIALS,base)
    train(dest,slot,TRIALS,base)
    print("end",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
