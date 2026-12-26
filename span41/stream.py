"""Common balanced physics for training and controls."""
import torch
from pulse38 import stream as previous
from . import fronts, rolls, shared


def mix(bank,work=None,both=True,paired=False,root=None):
    # Keep counts and index RNG unchanged for paired source ablations.
    assert tuple(map(len,bank))==previous.COUNTS
    result=list(bank)
    for j,func in ((1,fronts.bank),(2,rolls.bank)):
        if j==1 and not both:
            continue
        device=bank[j].device
        if device.type=='cuda':torch.cuda.empty_cache()
        def simulate():
            return func(device) if j==1 else func(device,pairs=paired)
        a=shared.share(root,"train"+str(j),simulate,device,(73728,4,235))
        assert a.shape==(73728,4,235)
        rnd=torch.Generator(device="cpu").manual_seed(414319+j)
        size=len(bank[j])
        b=torch.randperm(size+len(a),generator=rnd)[:size].to(device)
        use=b>=size
        old=bank[j]
        new=torch.empty_like(old)
        new[~use]=old.index_select(0,b[~use])
        new[use]=a.index_select(0,b[use]-size)
        result[j]=new
        del old,new,a
        if device.type=='cuda':torch.cuda.empty_cache()
    return result


def paired(bank,work=None):
    return mix(bank,work,paired=True)


def train(folders,device="cuda",root=None):
    return mix(previous.train(folders,device),paired=True,root=root)


def calibration(folders,device="cuda",n=192,root=None):
    assert n==192
    *old,idx,names=previous.calibration(folders,device,n)
    roles=[]
    for i,(x,y) in enumerate(old,1):
        def simulate():
            return torch.cat([fronts.bank(device,i),rolls.bank(device,i,pairs=True)]).flatten(0,1)
        plus=shared.share(root,"role"+str(i),simulate,device,(18*n,235))
        assert plus.shape==(18*n,235)
        roles.append((torch.cat([x,plus[:,:75]]).contiguous(),torch.cat([y,plus[:,75:]]).contiguous()))
    names=names+["Front"+str(j)for j in range(6)]+["Convection"+str(j)for j in range(12)]
    labels=torch.arange(len(names),device=device).repeat_interleave(n)
    assert len(names)==86 and torch.equal(labels[:len(idx)],idx)
    return (*roles,labels,names)
