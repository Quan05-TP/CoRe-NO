"""Use the already scored H29 release for retrospective diagnosis only.

Do not add any of these histories or targets to source risk or calibration.
This is a deliberately separate, labelled, off-cluster development set.
"""
import torch
import numpy as np
from . import pilot,development as D,atlas,check as K,experiment as E
from escape30 import laws,stage,curriculum
from inverse29 import custody,plan as A


def extract(folder,base):
    path=D.key(folder)/"released.npz"
    if not path.exists():
        x,r1=custody.blocks(base/"records","observed")
        y,r2=custody.blocks(base/"records","sealed")
        assert r1==r2
        y=y[:,A.I.CORE]
        assert np.array_equal(x[A.ORDER],np.load(base/"external29"/(A.MODE+".npy")))
        D.write(path,x=torch.as_tensor(x),y=torch.as_tensor(y))
    with np.load(path)as z:
        return torch.as_tensor(z["x"],device="cuda")


@torch.no_grad()
def prepare(folder,base):
    torch.set_num_threads(1)
    with curriculum.exact():
        x=extract(folder,base)
        print("replay",len(x),flush=True)
        path=D.key(folder)/"released_numeric.npz"
        if not path.exists():
            lib=atlas.prepare(*D.read(folder,"memory"))
            D.write(path,action=atlas.collect(x,lib))
        path=D.key(folder)/"released_physical.npz"
        if not path.exists():
            bank=laws.make(pilot.MODE,"cuda",samples=(65536,32768),cheap=True)
            inputs=laws.context(x,bank,batch=24)
            D.write(path,**{str(i):a for i,a in enumerate(inputs)})
        print("ready",flush=True)


def arrays(dev="released"):
    if dev=="released":
        return torch.repeat_interleave(torch.arange(len(A.PANELS),device="cuda"),
                             torch.tensor(A.LENGTHS,device="cuda"))
    raise ValueError(dev)


@torch.no_grad()
def test(folder,styles,keys=("DynamicCouple",),seeds=pilot.SEEDS[:1]):
    torch.set_num_threads(1)
    with curriculum.exact():
        for key in keys:
            for seed in seeds:
                z=E.source(folder,key,seed,"released")
                fields,h,answer=z[1]
                grid=arrays()
                print(key,seed,"Network",K.summary(fields[0],answer,grid),flush=True)
                for entry in styles:
                    style,config=(entry,{}) if isinstance(entry,str)else entry
                    a,_,_,_,aux,masses=E.action(z,style,config)
                    assert torch.isfinite(a).all() and torch.isfinite(aux).all()
                    print(key,seed,style,config,K.summary(a,answer,grid),flush=True)
