"""Additional shared-purchase controls. Each takes only one paid packet."""
import math,sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .aperture import CORE
from .aperture_reader import Chord,ARMS,objective,normalize,scale,precompute
from .aperture_fit import bank,fixed_actions,SECONDS,STEPS,SEEDS
from .references import Attend
from .operator import dense
from . import archive
from .budget import fit,purge,configure,digest
from .schedule import snapshot,validate_record
from .evaluate import await_fit

MORE=("DeepONet","SignedBranch","Senseiver","Position","SHRED","SignedMLP","OpenMix","Contrast")
ALL=ARMS+MORE


def history():
    # For each measurement store a time bin and a station. Verifies that
    # there are no collisions and leaves absent observations masked.
    from .aperture import GAPS,design
    tables=[]
    for g in GAPS:
        for scheme in design(g):
            xy=sorted({(i,j)for i,j,t in scheme})
            table=np.full((5,33),75)
            for j,(a,b,t)in enumerate(scheme):
                k=xy.index((a,b))
                assert table[t+4,k]==75
                table[t+4,k]=j
            pos=np.zeros((33,2))
            pos[:len(xy)]=(np.asarray(xy)+.5)/16.
            tables.append((table,pos))
    return tuple(map(np.stack,zip(*tables)))


class Control(nn.Module):
    def __init__(self,name):
        super().__init__()
        assert name in MORE
        self.name=name
        q=precompute()
        for k,v in q.items():
            self.register_buffer(k,torch.as_tensor(v,dtype=torch.long if v.dtype.kind=="i"
                                 else torch.float32),persistent=False)
        xy=(torch.tensor(CORE).float()+.5)/16.
        self.register_buffer("target",xy,persistent=False)
        if name in ("DeepONet","SignedBranch"):
            self.branch=nn.Sequential(nn.Linear(680,384),nn.LayerNorm(384),nn.SiLU(),
                dense(384,320,160))
            self.trunk=nn.Sequential(dense(2,128,160),nn.SiLU(),nn.Linear(160,160))
        elif name in ("Senseiver","Position"):
            d=96
            self.read,self.mix,self.pool,self.out=[Attend(d)for _ in range(4)]
            self.obs=nn.Linear(45,d)
            self.query=nn.Linear(39,d)
            self.head=dense(d,d,1)
            if name=="Senseiver":self.latents=nn.Parameter(torch.randn(1,24,d)*.06)
        elif name=="SHRED":
            idx,pos=history()
            self.register_buffer("idx",torch.tensor(idx),persistent=False)
            self.register_buffer("pos",torch.tensor(pos).float(),persistent=False)
            self.init=nn.LSTMCell(166,176)
            self.cell=nn.LSTMCell(176,176)
            self.decode=nn.Sequential(dense(176,352,256),nn.ReLU(),nn.Linear(256,16))
        elif name=="SignedMLP":
            self.mlp=nn.Sequential(dense(680,384,384),nn.SiLU(),dense(384,256,16))
        else:
            d=192
            self.path=nn.Linear(450,d,bias=False)
            self.rate=nn.Linear(75,d,bias=False)
            self.state=dense(2*d+230,d,d)
            self.change=nn.ModuleList([nn.Linear(d,d,bias=False)for _ in range(2)])
            self.gate=nn.ModuleList([dense(d*3,d,d)for _ in range(2)])
            self.base=nn.Linear(d,16,bias=False)
            self.skip=nn.Linear(d,16,bias=False)
            self.weights=dense(d,96,16)

    charts=Chord.charts
    back=Chord.back
    forward=Chord.forward

    def embed(self,xy):
        v=(xy[...,None]*torch.arange(1,10,device=xy.device)*(math.pi*16/18.)).flatten(-2)
        return torch.cat((xy,v.sin(),v.cos()),-1)

    def estimate(self,packet):
        x,g,d,j,unit=self.charts(packet)
        n=len(x)
        if self.name in ("Senseiver","Position"):
            a=g[:,0,:225].view(n,75,3)
            inp=torch.cat((self.embed(a[:,:,:2]),a[:,:,2:],x[:,0].view(n,6,75).transpose(1,2)),2)
            u=self.obs(inp)
            q=self.query(torch.cat((self.embed(self.target)[None].expand(n,-1,-1),
                 packet[:,None,76:77].log().expand(-1,16,-1)*.25),2))
            z=self.read(self.latents.expand(n,-1,-1)if self.name=="Senseiver"else q,u)
            z=self.mix(z,z)
            z=self.pool(z,z)
            pred=self.out(q,z)if self.name=="Senseiver"else self.out(z,u)
            return self.head(pred).squeeze(-1),unit
        if self.name=="SHRED":
            k=packet[:,75].long()
            idx=self.idx.index_select(0,k).flatten(1)
            pos=self.pos.index_select(0,k).flatten(1)
            def bin(v):return torch.cat((v,v[:,:1]*0),1).gather(1,idx).view(n,5,33)
            w=bin(x[:,0,:75])
            a=bin(d[:,0])
            mask=(idx<75).to(x.dtype).view(n,5,33)
            zero=x.new_zeros(n,176)
            first=second=(zero,zero)
            for i in range(5):
                value=torch.cat((w[:,i],a[:,i],mask[:,i],pos,.25*packet[:,76:77].log()),1)
                ok=mask[:,i].any(1,keepdim=True)
                def next_pair(old,new):return tuple(torch.where(ok,p,t)for t,p in zip(old,new))
                first=next_pair(first,self.init(value,first))
                second=next_pair(second,self.cell(first[0],second))
            return self.decode(second[0]),unit
        if self.name in ("DeepONet","SignedBranch","SignedMLP"):
            def act(u):
                q=torch.cat((u,g),2)
                if self.name=="SignedMLP":return self.mlp(q)
                return self.branch(q)@self.trunk(16*self.target).T/math.sqrt(160)
            out=act(x)
            if self.name!="DeepONet":out=.5*(out-act(-x))
            return self.back(out).mean(1),unit
        y=self.path(x)
        z=self.rate(d)
        state=self.state(torch.cat((y.square().log1p(),(y*z).asinh(),g),2))
        for layer,gate in zip(self.change,self.gate):
            delta=layer(y)
            transfer=(delta*y).asinh()
            if self.name=="Contrast":
                transfer=(transfer-transfer.mean(1,True))
            state=state+gate(torch.cat((state,transfer,state.mean(1,True).expand_as(state)),2))
            y=y+delta*state.tanh()
        body=self.back(self.base(y)+self.skip(z*(1+state.tanh())))
        return (body*self.back(self.weights(state)).softmax(1)).sum(1),unit


def build(name):return Control(name)if name in MORE else Chord(name)


def run(home,slot,prior):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    await_fit(prior/f"lane{slot}.log",slot,timeout=54000)
    torch.cuda.set_per_process_memory_fraction(.48)
    seed=SEEDS[slot]
    data=bank(home/"source",0)
    key=digest(data)
    data=fixed_actions(data,seed)
    plan=digest(data[:,-1])
    old=archive.get(home/"fit"/f"Chord_{slot}.json")
    assert key==old["source"]and plan==old["actions"]
    opts=dict(factory=build,loss_fn=objective,lr=.00054,batch=128)
    fit("Chord",data,59417,limit=4.,steps=128,**opts)
    for name in MORE[slot:]+MORE[:slot]:
        f=home/"fit"/f"{name}_{slot}.json"
        t=f.with_suffix(".pt")
        purge()
        if not f.exists():
            model,stats,states=fit(name,data,seed,limit=SECONDS,steps=STEPS,**opts)
            archive.put(f,dict(source=key,actions=plan,stats=stats,file=snapshot(t,states)))
            del model,states
        m=archive.get(f)
        validate_record(m,name,seed,.00054,SECONDS,STEPS)
        assert (key,plan,archive.stamp(t))==(m["source"],m["actions"],m["file"])
        assert m["stats"]["draw"]==old["stats"]["draw"]
        print("checked",slot,name,flush=True)
    print("end",slot,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
