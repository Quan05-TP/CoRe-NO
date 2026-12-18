"""One global seed per A800. Never load test data or target source arrays."""
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from candidate import paired,fit
from resolve import fair
from . import model


if __name__=="__main__":
    b=Path(sys.argv[1])
    group=sys.argv[2]
    if group not in ("real","mixed"):
        raise ValueError(group)
    loader=SimpleNamespace(source_data=paired.augment if group=="mixed" else fair.source_data,
        joint=fair.joint,choose=fair.choose,common=fair.common,signed=fair.signed,
        __name__="scope",__file__=model.__file__)
    with patch.multiple(fit,ARMS=model.ARMS,build=model.build,objective=model.objective,
                        fair=loader,ensemble=model.modes):
        fit.work(b/"public",b/group,int(sys.argv[3]))
