"""Comparison on identical 16-source minibatches, access masks and time caps.

No test answer imports. The clock includes learned priors and all
optimization setup. Deployment and calibration are recorded separately.
"""
import torch,time
import numpy as np
from ..h15 import fit as F,operator
from ..h18 import losses
from ..h19 import matrix as M
from ..h20 import joint as J
from ..h21 import matches as H,radii as R
from ..h21.aligned import signed
from . import optimizer,supply,sector,beacon,movement,schur,balance,reveals,relay,accord,sharing,polarity

MODES=H.MODES
BATCH=320
CAP=39.
FIXED=1024
N=200
LINKS=120
CROSSED=80
LR=M.LR
SEEDS=(173628,237917,336553,467173,539121,628525,755493,848239)
XSEEDS=(129481,951393)
FAMILY=("Flow.Free","Flow.Joint","Dispatch.NoLaw","Opening.Free","Opening.Kinetic",
        "Dual.Free","Dual.Transfer","Arrival.Fixed","Arrival.Joint","Passage.Fixed",
        "Passage.Rigid","Caustic.Joint","Shelter.Joint","Rim.Joint","Transfer.Joint")
H21=("Full-pace-coherent","Full-pace-direct","First-pace-direct","First-pace-coherent",
     "Full-pace-fixed","Aligned.Radius","Aligned.Joint","Aligned.Move","Aligned.First",
     "Aligned.Direct","Aligned.Signed","Shell.Move-pace-coherent")
ORIGINAL=M.STD+FAMILY+H21
LOCAL=("Hybrid","Direct","Registered","Sector","FastRate","NoForce","Balance",
       "NoParity","NoAffinity","Revelation","RandomReveal","FinalReveal",
       "Relay","Crest","OnlyPhase","OnlyScale","MuteRelay","FalseRelay",
       "Accord","BlindAccord","SourceOnly","Discord","Sharing","Confuse",
       "Polarity","Symmetric","LatentSign")
NEURAL=ORIGINAL+LOCAL

def build(arm,mode,data,h=192,k=32,depth=4):
    if arm in ORIGINAL:return H.build(arm,mode,data)
    fit=data["fit"]
    if arm in schur.OPTIONS:
        return schur.Resolve(mode,fit,arm,h,k,depth,crossed=fit[supply.CROSS])
    if arm in movement.OPTIONS:return movement.Movement(mode,fit,arm,h,k,depth)
    if arm in polarity.RULES:return polarity.Reader(mode,data,arm,h,k,depth)
    if arm in sharing.RULES:return sharing.Share(mode,data,arm,h,k,depth)
    if arm in accord.RULES:return accord.Accord(mode,data,arm,h,k,depth)
    if arm in relay.RULES:return relay.Relay(mode,data,arm,h,k,depth)
    if arm in balance.RULES:return balance.Receiver(mode,fit,arm,h,k,depth)
    if arm in reveals.RULES:return reveals.Reveal(mode,fit,arm,h,k,depth)
    if arm in sector.RULES:return sector.Model(mode,fit,arm,h,k,depth)
    if arm in beacon.RULES:return beacon.Model(mode,fit,arm,h,k,depth)
    raise ValueError(arm)

def aligned(m,z,y,n):
    state,gain=m.encode(z)
    a=m.read(state[:-n],gain[:-n],1)[:,0,m.central]
    f=m.read(state[-n:],gain[-n:],m.rank)
    p=torch.cat([a,f[:,0,m.central]])
    t=y[-n:,16:516].view(n,5,100)
    pred=f[:,0].reshape_as(t)
    obj=operator.objective
    base=obj(p,y[:,:16])+.24*obj(pred,t)+.06*obj(pred[:,2:]-pred[:,1:-1],t[:,2:]-t[:,1:-1])
    _,con=losses.paired(pred[-LINKS:],t[-LINKS:],y[-LINKS:,-1],"Consistency")
    base=base+.375*con
    if m.rule in ("First","Ring"):return base
    if m.rule in ("Radius","Signed"):
        v,c,r=m.radial_moments(state,z)
        q,b=R.labels(y[:,:16],r)
        base=base+.37*((v-q).square().mean()+2.*(c-b).square().mean())
        if m.rule=="Signed":return base
    def shuffle(x):
        return x.reshape(10,n//10,-1).roll(2,1).reshape_as(x) if m.rule=="Shuffle"else x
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


def tasks(arm,d):
    if len(d["fit"])!=16 or set(d["aux"])!=set(range(6,16)):
        raise ValueError("incorrect dense inputs")
    if arm in ORIGINAL and not (H.native(arm)or arm in H.ALIGNED or M.dense(arm)):
        return d["fit"],None
    def estimate(m,z,y):
        if arm in H.ALIGNED:return aligned(m,z,y,N)
        if H.native(arm):return m.loss(z,y,N)
        if isinstance(m,polarity.Reader):return polarity.objective(m,z,y,N)
        if isinstance(m,sharing.Share):return sharing.objective(m,z,y,N)
        if isinstance(m,accord.Accord):return accord.objective(m,z,y,N)
        if isinstance(m,relay.Relay):return relay.objective(m,z,y,N)
        if isinstance(m,balance.Receiver):return balance.objective(m,z,y,N)
        if isinstance(m,reveals.Reveal):return reveals.objective(m,z,y,N)
        if isinstance(m,sector.Model):return sector.objective(m,z,y,N)
        if isinstance(m,beacon.Model):return beacon.objective(m,z,y,N)
        if isinstance(m,schur.Resolve):return schur.objective(m,z,y,N)
        if isinstance(m,movement.Movement):return movement.objective(m,z,y,N)
        if arm in ORIGINAL:return losses.learn(m,z,y,N,LINKS,M.split(arm)[1])
        raise ValueError(arm)
    return supply.rows(d),estimate

def train(arm,mode,d,seed,seconds=CAP,fixed=FIXED):
    F.seedall(seed)
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin=time.monotonic()
    m=build(arm,mode,d).cuda()
    many,loss=tasks(arm,d)
    rec,best,early=optimizer.train(m,many,d["dev"],seed,arm,cap=seconds,base=F.elapsed(begin),
            batch=BATCH,limit=500000,formal=True,fixed_steps=fixed,warm_lr=LR,anneal=True,
            objective=loss,npaired=supply.NPAIRED)
    if early is None or rec["chosen"]<=0 or max(s[1]for s in rec["checks"])>seconds:
        raise ValueError(("missing snapshot",arm,rec["steps"],seconds))
    rec.update(mode=mode,peak=torch.cuda.max_memory_allocated(),dense=bool(loss))
    return m,best,early,rec

def check(r,seed,mode,arm,cap=CAP,fixed=FIXED):
    if (r["seed"],r["mode"],r["arm"],r["fixed_steps"],r["cap"],r["batch"],r["lr"])!=(
        seed,mode,arm,fixed,cap,BATCH,LR):raise ValueError("recipe")
    checks=r["checks"]
    last=0
    for k,t,err,p in checks:
        if not (k>last and k%16==0 and 0<t<=cap and np.isfinite(err)and len(p)==16
                and min(p)>=0 and np.isclose(sum(p)/16,err)):raise ValueError("checkpoint")
        last=k
    if r["chosen"]!=min(checks,key=lambda v:v[2])[0]:raise ValueError("selection")
    if fixed not in [x[0]for x in checks]:raise ValueError("common step")

@torch.no_grad()
def forecast(m,x):
    return H.forecast(m,x)
