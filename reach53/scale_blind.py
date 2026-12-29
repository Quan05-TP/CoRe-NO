"""Five-cohort, source-only training and label-free inference on all 78 methods."""
from pathlib import Path
import sys
import torch
from . import scale_plan as plan
from . import center_plan as center
from .witness_blind import lane as forward,seal as verify,classical
from .schedule import compare,train
from .budget import configure
from .evaluate import await_fit


def extension(dest,archive):return (dest,plan,(archive,center.ARMS))


def lane(dest,i,fit,src,base,more,witness,archive):
    forward(dest,i,witness,src,base,more,extension=extension(fit,archive))


def seal(dest,fit,src,base,more,witness,archive):
    verify(dest,witness,src,base,more,extension=extension(fit,archive))


def run(dest,i,previous,base):
    configure()
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(previous/f"lane{i}.log",i,timeout=27000)
    compare(dest,i,plan.ARMS,source=base)
    train(dest,i,plan.ARMS,source=base)
    print("end",i,flush=True)


if __name__=="__main__":
    dest=Path(sys.argv[1])
    if sys.argv[2]=="classic":classical(dest,sys.argv[3],Path(sys.argv[4]))
    elif sys.argv[2]=="fit":run(dest,int(sys.argv[3]),*map(Path,sys.argv[4:]))
    elif sys.argv[2]=="seal":seal(dest,*map(Path,sys.argv[3:]))
    else:lane(dest,int(sys.argv[2]),*map(Path,sys.argv[3:]))
