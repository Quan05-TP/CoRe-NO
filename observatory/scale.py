"""Reproduce H9 on source-only splits with 1, 4 and 16x device-update budgets."""
from pathlib import Path
from unittest.mock import patch
import sys
import torch
from evolve import clockfit
from types import SimpleNamespace
from resolve import fair
from pathway.train import objective,choose
from candidate import paired, fit
from transit import model, train

ARMS = ("Flow","RefFNO","RefConvGRU")
CAPS = (12,48,192)


def run(root, slot):
    original = clockfit.fit
    for cap in CAPS:
        def timed(*args, **kwargs):
            kwargs["cap"] = float(cap)
            return original(*args, **kwargs)
        print("budget",cap,flush=True)
        loader = SimpleNamespace(source_data=paired.augment, joint=objective, choose=choose,
                                 common=fair.common, signed=fair.signed, __name__="scale",__file__=__file__)
        with patch.multiple(fit,ARMS=ARMS,build=model.build,objective=train.loss,
                            fair=loader,ensemble=model), patch.object(clockfit,"fit",timed):
            fit.work(root/"public",root/("scale"+str(cap)),slot)
    print("SCALE COMPLETE",slot,flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]))
