"""Replay frozen checkpoints plus fresh loss and pooling arms."""
from pathlib import Path
import sys
from . import center_plan as plan
from .witness_blind import lane as forward,seal as verify,classical


def lane(dest,i,train,src,base,more,witness):
    forward(dest,i,witness,src,base,more,extension=(train,plan))


def seal(dest,train,src,base,more,witness):
    verify(dest,witness,src,base,more,extension=(train,plan))


if __name__=="__main__":
    dest=Path(sys.argv[1])
    if sys.argv[2]=="classic":classical(dest,sys.argv[3],Path(sys.argv[4]))
    elif sys.argv[2]=="seal":seal(dest,*map(Path,sys.argv[3:]))
    else:lane(dest,int(sys.argv[2]),*map(Path,sys.argv[3:]))
