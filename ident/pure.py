"""Export raw exterior-only measurements for whole-family transfer."""
import argparse
from pathlib import Path
import numpy as np

from . import panels


def export(src,out,tasks=panels.TASKS):
    for layout in ("dense","sparse"):
        dest=Path(out)/layout
        dest.mkdir(exist_ok=True,parents=True)
        (dest/"EXTERIOR_ONLY").write_text("Only raw exterior test measurements. No target calibration.\n")
    for task in tasks:
        filename=f"{task}.test.npz"
        with np.load(Path(src)/filename,allow_pickle=False) as f:
            # Mask before spatial averaging. The bin edges coincide with the
            # central half of each raw field. No target means are involved.
            z=f["field"].copy()
            m,n=z.shape[1:]
            z[:,m//4:3*m//4,n//4:3*n//4]=0.
            values=panels.coarsen(z)
            for layout in ("dense","sparse"):
                mask=panels.sensor(layout)
                x=np.zeros((len(values),3,20,20),"f4")
                x[:,0,mask]=values[:,mask]
                x[:,1:,mask]=1.
                panels.save(Path(out)/layout/filename,x=x,group=f["group"])
        print(task,len(values),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("src")
    parser.add_argument("out")
    export(**vars(parser.parse_args()))
