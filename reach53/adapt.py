"""Match simulated motion statistics across the separator, with independent latent draws."""
import torch
from .fields import physical
from .source import draw, bank, INDEX, DEV, ACTIVE, PAIRS, PRIMARY, LONG, pack


def hybrid(layout,n,kind,seed,device='cpu',noise=True):
    # No index of a real source or of the hidden solution. Only the gap
    # in the public geometry changes the mix of simulated conditions.
    if layout.gap<=8:
        return draw(layout,n,kind,seed,device,noise)
    return physical(layout,n,kind,seed,device,noise)


def varied(layout,n,kind,seed,device='cpu',noise=True):
    if (seed%17)<6:
        return physical(layout,n,kind,seed,device,noise)
    return draw(layout,n,kind,seed,device,noise)


@torch.no_grad()
def balanced(slot,n,device,stage,sampler=draw,cycle=1):
    """Cross independent geometry and family assignments.

    Each block includes all latent families and each family appears once in
    each protocol. Draw multiple assignments independently of the labels.
    """
    import random
    assert 0<=slot<8 and 0<=stage<100 and 1<=cycle<=5
    base=600000000+stage*1000000+slot*10000
    shuffle=random.Random(base)
    g=torch.Generator(device=device).manual_seed(base+1249)
    agenda=[]
    for rep in range(cycle):
        shuffled=[shuffle.sample(range(16),16) for _ in range(8)]
        for i in range(16):
            for j in range(8):
                if j<3:
                    layout=PRIMARY[(i*3+j+slot*5+rep)%len(PRIMARY)]
                elif j==3:
                    layout=LONG[(i+slot+rep)%len(LONG)]
                elif j<6:
                    layout=shuffle.choice(DEV)
                else:
                    layout=ACTIVE[(2*i+j+slot+rep)%len(ACTIVE)]
                # Avoid deterministic aliasing between the latent family
                # and a particular sampling period or pitch.
                kind=shuffled[j][i]
                agenda.append((layout,kind,j>=6))
    shuffle.shuffle(agenda)
    rows=[]
    for i,(layout,k,active) in enumerate(agenda):
        o,y,d=sampler(layout,n,k,base+i+1,device)
        a=torch.randint(len(PAIRS),(n,),generator=g,device=device) if active else None
        rows.append(pack(layout,o,y,d,a))
    out=torch.cat(rows)
    if out.shape!=(len(agenda)*n,125) or not torch.isfinite(out).all():
        raise ValueError("invalid source")
    return out


def mixed(variant,device="cuda",stage=7,n=1024,slots=8):
    sampler={"Base":draw,"Shift":physical,"Hybrid":hybrid,"Varied":varied}[variant]
    return torch.cat([balanced(i,n,device,stage,sampler)for i in range(slots)])
