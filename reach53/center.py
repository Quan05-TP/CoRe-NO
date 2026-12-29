"""Separate unknown chart offsets from within-patch structure."""
from .frames import risk,split
from .operator import Reach
from .flow import Flow
from .recovery import Relay
from .center_plan import ARMS


def pool(charts,logits,strip=True):
    """y = M pool_shared(z) + C pool_site(C z), M the patch average.

    For any B by G by L by 1 offsets, the second term is invariant.
    Ablation strip=False retains offsets going into the sitewise mix.
    """
    means,residual=split(charts)
    mean=(means*logits.mean(-1,True).softmax(1)).sum(1)
    source=residual if strip else charts
    contrast=split((source*logits.softmax(1)).sum(1))[1]
    return mean+contrast


class Separate(Reach):
    def __init__(self,kind):
        super().__init__("NoProduct")
        self.strip=kind!="CenterOnly"

    def combine(self,charts,logits):
        return pool(charts,logits,self.strip)


def build(arm):
    assert arm in ARMS
    if arm in ("PartitionFocus","Partition","CenterOnly"):
        net=Separate(arm)
    elif arm=="FlowFocus":net=Flow("Flow")
    elif arm=="RelayFocus":net=Relay("RelayPlain")
    else:net=Reach("NoProduct")
    if arm!="Partition":net.focus=arm
    return net


def focused(y,p,mode,weight):
    """y and p already share the bounded training denominator."""
    full=risk(y,p)
    a,b=split(y)[1],split(p)[1]
    centered=risk(a,b)
    if mode=="LeadOnly":
        h=(a.square().mean(-1)+.025).sqrt()
        loss=(1.-weight)*full+weight*(centered*(.5+.5/h))
    else:
        loss=.2*full+.8*centered
    if mode=="EqualFocus":return loss.mean()
    return (.8*loss[:,0]+.1*(loss[:,1]+loss[:,2])).mean()
