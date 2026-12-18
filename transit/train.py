"""Train H9 with H8's budget and scoring objective, optional exterior probe loss."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from candidate import fit,paired
from pathway.train import objective,choose
from resolve import fair
from . import model


def loss(p,y):
    if isinstance(p,tuple):
        return objective(p[0],y)+.025*p[1]
    return objective(p,y)


def run(b,group,seed,engine=model):
    if group not in ("spectral","relay","source"):
        raise ValueError(group)
    loader=SimpleNamespace(source_data=fair.source_data if group=="source" else paired.augment,
        joint=objective,choose=choose,common=fair.common,signed=fair.signed,
        __name__="train9",__file__=__file__)
    with patch.multiple(fit,ARMS=engine.ARMS,build=engine.build,objective=loss,
                        fair=loader,ensemble=engine):
        fit.work(b/"public",b/group,seed)


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
