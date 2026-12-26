"""Simulation extension for every reader. Keep independent draws by role."""
import torch
from . import echoes
from frontier36 import stream

COUNTS=(118784,190464,270336)
LABELS=("Images","Torus")


def extend(bank,batches=288,batch=192):
    assert len(bank)==3
    device=bank[0].device
    for j,k in enumerate(LABELS,1):
        v=echoes.simulate(k,"Study",device,batches,batch)
        total=torch.cat([bank[j],v])
        g=torch.Generator(device="cpu").manual_seed(3802367+j)
        bank[j]=total.index_select(0,torch.randperm(len(total),generator=g).to(device))
    return bank


def train(folders,device="cuda"):
    a=extend(stream.train(folders,device))
    assert tuple(len(z)for z in a)==COUNTS
    return a


def calibration(folders,device="cuda",n=192):
    *old,label,names=stream.calibration(folders,device,n,extra=True)
    k=len(names)
    assert k==56 and n%4==0
    rows=[]
    for base,role in zip(old,("Law","Tune","Verify")):
        out=[torch.cat(base,1)]
        for key in LABELS:
            z=echoes.simulate(key,role,device,6,n//4)
            assert z.shape==(6*n//4,4,235)
            out.append(z.flatten(0,1))
        x=torch.cat(out,0)
        rows.append((x[:,:75].contiguous(),x[:,75:].contiguous()))
    names=names+[key+str(i)for key in LABELS for i in range(6)]
    labels=torch.arange(len(names),device=device).repeat_interleave(n)
    assert torch.equal(labels[:len(label)],label)
    return (*rows,labels,names)
