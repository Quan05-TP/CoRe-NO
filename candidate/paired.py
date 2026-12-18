"""Same synthetic pairs and source data for the second comparison."""
from pathlib import Path
import sys
import numpy as np
import torch
from resolve import fair
from . import fit, ensemble

ARMS=ensemble.ARMS + fair.common.CONTROLS + ("Signed",)


def augment(public, task, split):
    arrays,pins=fair.source_data(public,task,split)
    if split!="train":
        return arrays,pins
    f=public.parent/"pairs.npz"
    with np.load(f) as z:
        readings,y=z["readings"],z["y"]
    x=np.zeros((len(readings),5,20,20),dtype="f4")
    x[:,:,fair.panel.MASK]=readings
    pins["pairs.npz"]=fair.panel.sha(f)
    x=np.concatenate((np.tile(arrays[0],(12,1,1,1)),np.repeat(x,2,axis=0)))
    y=np.concatenate((np.tile(arrays[1],(12,1,1)),y.reshape(-1,2,100)))
    return [x,y],pins


if __name__=="__main__":
    from unittest.mock import patch
    from . import paired
    # Use an isolated source loader so the unaugmented path remains unchanged.
    class Loader:
        joint=staticmethod(fair.joint)
        build=staticmethod(fair.build)
        choose=staticmethod(fair.choose)
        source_data=staticmethod(augment)
        common=fair.common
        signed=fair.signed
        __name__="paired"
        __file__=__file__
    with patch.multiple(fit, ARMS=ARMS, fair=Loader):
        fit.work(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
