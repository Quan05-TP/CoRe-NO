"""Use historical station innovations to compare old and new decoders.

Training, orientation and amplitude are the same as Flow. A single
signed path family decodes a field plus optional second-moment factors.
An auxiliary head estimates bounded signed responses at observable
radii derived from the acquired trace. No target inputs at test time.
"""
import torch
from torch import nn
from ..h15 import reader,operator
from ..h15.source import rms
from ..h17 import ascent,propagation
from ..h18 import losses
from ..h20 import carrier as C,joint as J
from . import shell as H,radii as R

RULES=("Move","Even","Free","First","Ring","Fixed","Joint","Phase","Scale","Shuffle",
       "Signed","Odd","Plain","Radius","Separate","Direct","Rigid","Reset","Flat","Still")
class Model(ascent.Flow):
    def __init__(self,mode,rule,data,h=192,k=32):
        if rule not in RULES:raise ValueError(rule)
        super().__init__(reader.geometry(mode),data["fit"],reader.group(mode),"Joint",h,k)
        self.rule=rule
        self.direct=rule=="Direct"
        tail={"Fixed":"fixed","Rigid":"noscale","Separate":"separate","Reset":"reset",
              "Flat":"flat","Still":"static"}.get(rule,"coherent")
        self.map=C.Dictionary(h,k,tail)
        self.shell=H.Transport(h,rule if rule in ("Free","Even")else "Move")
        self.use_shell=rule in ("Move","Even","Free","Ring","Radius")
        self.rank=3 if rule in ("Joint","Phase","Scale","Shuffle","Plain","Move","Even","Free","Direct",
                            "Fixed","Rigid","Reset","Flat","Still","Separate","Radius")else 1
        self.extra=nn.Linear(h,2*h)
        self.extra.bias.data.zero_()
        self.extra.weight.data.mul_(.4)
        self.unconstrained=nn.Linear(h,500)
        self.unconstrained.weight.data.mul_(.11)
        self.unconstrained.bias.data.zero_()
        self.radial=nn.Linear(h,13*16)
        self.radial.weight.data.mul_(.15)
        self.radial.bias.data.zero_()
        self.cost=nn.Sequential(nn.LayerNorm(h),nn.Linear(h,64),nn.SiLU(),nn.Linear(64,13))
        for key,item in (("basis",J.geometry()[0]),("times",torch.tensor([-3.5,-1.5,-.5,.5,1.5])),
                         ("depths",torch.arange(1,11).float()),
                         ("radii",torch.tensor([.008,.02,.04,.07,.11,.17,.25,.36,.50,.7,1.,1.5,2.4]))):
            self.register_buffer(key,item)
        self.action=None
    def read(self,state,gain,rank):
        x=state
        if rank==3:
            extra=self.extra(x).view(len(x),self.g,2,-1).transpose(1,2)
            x=torch.cat([x[:,None],extra],1).flatten(0,1)
        t=self.unconstrained(x) if self.direct else self.map.field_at(x,self.times,self.depths)
        if self.use_shell:t=self.shell(x,t)
        v=t.gather(2,self.order.expand(len(x),-1,-1))*self.sign[None,:,None]
        return v.mean(1).view(len(state),rank,500)*gain
    def decode(self,state,gain,count=0):
        v=self.read(state,gain,1)[:,0]
        return v[:,self.central],None,v[-count:]if count else None
    def forward(self,z):
        return self.read(*self.encode(z),1)[:,0,self.central]
    def radial_moments(self,state,z):
        n=len(z)
        m=self.radial(state).view(n,self.g,13,16)
        y=m.gather(-1,self.output[None,:,None,:].expand_as(m))*self.sign[None,:,None,None]
        c=self.cost(state.mean(1)).sigmoid()
        rate=rms(z[:,:8]-z[:,8:16])+.005
        return y.mean(1),c[:,:,None],(rate*self.radii)[:,:,None]

def signed(v):
    # Odd features of the hidden time differences at a common scale.
    # A smooth normalization avoids exceptional gradients at a zero response.
    q=rms(v.flatten(1))
    return v/(q[:,None]+.12)

def learning(m,z,y,n):
    state,gain=m.encode(z)
    a=m.read(state[:-n],gain[:-n],1)[:,0,m.central]
    f=m.read(state[-n:],gain[-n:],m.rank)
    p=torch.cat([a,f[:,0,m.central]])
    t=y[-n:,16:516].view(n,5,100)
    pred=f[:,0].reshape_as(t)
    obj=operator.objective
    base=obj(p,y[:,:16])+.24*obj(pred,t)+.06*obj(pred[:,2:]-pred[:,1:-1],t[:,2:]-t[:,1:-1])
    _,con=losses.paired(pred,t,y[-n:,-1],"Consistency")
    base=base+.375*con
    if m.rule in ("First","Ring"):return base
    if m.rule in ("Radius","Signed"):
        v,c,r=m.radial_moments(state,z)
        q,b=R.labels(y[:,:16],r)
        base=base+.37*((v-q).square().mean()+2.*(c-b).square().mean())
        if m.rule=="Signed":return base
    def shuffle(x):
        return x.reshape(6,n//6,-1).roll(2,1).reshape_as(x) if m.rule=="Shuffle"else x
    if m.rule!="Plain":
        # Signed depth and scale labels remove the global sign ambiguity.
        # The moment objective remains a separate test of cross-site products.
        a,b=J.features(signed(pred)[:,None],m.basis)
        p,q=J.features(signed(t)[:,None],m.basis)
        odd=(a-shuffle(p)).square().mean()+.055*(b-shuffle(q)).square().mean()
        base=base+.08*odd
    if m.rank==1:return base
    amp=gain[-n:,0].clamp_min(.003)
    obs=J.gram(J.normalize(f.view(n,3,5,100),amp),m.basis)
    true=J.gram(J.normalize(t[:,None],amp),m.basis)
    if m.rule!="Scale":base=base+.025*(obs[0]-shuffle(true[0])).square().mean()
    if m.rule!="Phase":base=base+.025*((obs[1]-shuffle(true[1]))/6.).square().mean()
    return base
