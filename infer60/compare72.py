"""Decision and reader comparison book. No simulation or target data access."""
from collections import OrderedDict
import torch,numpy as np
from . import evidence72 as e, sim72 as sim, build72 as base, radial72 as rd, action72 as pol
from . import book70 as b
from .registry import TICKS,SLOTS,ar

INTERVENTIONS=("NoDrift","Permute","SpaceOnly","RawWindow")
HEADS=tuple("H72"+k for k in rd.HEADS)
RULES=tuple("H72"+k for k in pol.NAMES)
ABRIDGED=("Flux","ExteriorResidual","PlainPool")
DEVICES=("MeasuredRisk","LocalRisk","PowerRisk","WorstSide","SampleShift")
RNEW=HEADS+ABRIDGED+tuple("Field"+k for k in INTERVENTIONS)
ANEW=RULES+DEVICES+tuple("Measure"+k for k in INTERVENTIONS)
READERS=RNEW+b.READERS
ACTIONS=ANEW+b.ACTIONS
ALL=ACTIONS+b.EXTRA
FIXED=tuple(ACTIONS.index("Old"+k)for k in b.NAMES)
assert len(set(READERS))==len(READERS)==241
assert len(set(ALL))==len(ALL)and len(ACTIONS)==115
assert len(HEADS)==8 and len(RULES)==7
RESULTS=rd.L*(rd.K+2)+3
CASE=5


def scores(home,i):
    out={}
    fits=[]
    for name,kinds,module in (("reader",rd.HEADS,rd),("decision",pol.NAMES,pol)):
        keys=set()
        for t in TICKS:
            group=set()
            for k in kinds:
                d,_=module.verify(home,i,t,k)
                stats=d["stats"]
                out[t+"_"+name+"_"+k]=d["file"]
                keys.add(stats["draw"])
                group.add(d["key"])
                fits.append(dict(slot=i,clock=t,role=name,method=k,
                   params=stats["parameters"],used_steps=stats["used"][t][0],
                   used_seconds=stats["used"][t][1],time_steps=stats["used"]["time"][0],
                   time_seconds=stats["used"]["time"][1],fixed_seconds=stats["used"]["fixed"][1],
                   seconds=stats["seconds"],draw=stats["draw"],train=d["key"],
                   weight=d["file"],seed=stats["seed"],peak=stats["peak_bytes"]))
            assert len(group)==1
        assert len(keys)==1
    prev=b.replay.old.match68.verify(home,i,base.BASE)
    out["H53"]=prev["file"]
    for t in TICKS:
        q=ar.get(rd.folder(home,i,t)/"source.json")
        assert q["base"]==prev["file"]
    return out,fits


def init(home,i,t,buy,device="cuda"):
    anchor=b.replay.old_model(home,i,"SelfScale",t,device)
    if buy:nets={k:pol.get(home,i,t,k,device)[0]for k in pol.NAMES}
    else:nets={k:rd.get(home,i,t,k,device)[0]for k in rd.HEADS}
    return anchor,nets


def heuristics(g,x,y,pil,maps,anchor):
    # External fields held out by side, projected toward measurable directions.
    scale,ctx,pat=e.pilot(pil)
    dx=e.pilot(x[:,:,0,:27])[2]
    sim=(e.dot(pat,dx).abs()*6.).softmax(-1)
    group=e.groups(g,pil.device)
    rules=[]
    for j in range(6):
        v=x[:,:,j]
        bank,meta=e.form(g,j,v,y,maps,anchor)
        estimate=bank[:,:,:3].mean(2)
        err=e.rms(e.ctr(estimate-y.double()))
        div=e.rms(e.ctr(y.double()))
        global_loss=err.mean(1,True).expand(-1,pil.size(1),-1)
        nearby=sim@err
        # Conditional variance for a common fitted population. No current packet.
        var=meta[:,1:2,None].expand_as(global_loss)
        high=(err[:,group].mean(2)/div[:,group].mean(2)).amax(1,True).expand_as(global_loss)
        shift=(err.reshape(len(v),4,8).mean(2)[:,-2:].mean(-1)[:,None,None]).expand_as(global_loss)
        rules.append(torch.cat((global_loss,nearby,var,high,shift),-1))
    return torch.stack(rules,-2).flatten(0,1).argmin(1)


@torch.no_grad()
def actions(g,h,x,y,pil,models,variants=INTERVENTIONS):
    anchor,nets=models
    def costs(z,k):
        raw=nets[k](z.flatten(0,1))
        return raw[0],raw[1]
    maps=sim.maps(h,g)
    z=pol.history(g,x,y,maps,pil,anchor)
    pred=[costs(z,k)for k in pol.NAMES]
    witness=torch.cat((pred[0][0][...,None],pred[0][1]),-1)
    choices=torch.stack([q[0].argmin(-1)for q in pred],1)
    chosen=[choices,heuristics(g,x,y,pil,maps,anchor)]
    for var in variants:
        maps=sim.maps(h,g,var)
        f=pol.history(g,x,y,maps,pil,anchor)
        chosen.append(costs(f,pol.MAIN)[0].argmin(-1,True))
    return torch.cat(chosen,1).byte(),witness.double()


def apply(anchor,nets,g,a,x,y,q,maps,full):
    v,s=e.encode(g,a,x[:,:,a],y,q,maps,anchor)
    v=v.flatten(0,1)
    s=s.flatten(0,1)
    out=[]
    for k in rd.HEADS if full else (rd.MAIN,):
        u,w=nets[k](v)
        out.append(u.double()*s)
        if k==rd.MAIN:audit=w
    if full:
        bank=v[:,rd.CONTEXT:].reshape(-1,e.K,16).double()*s[:,None]
        out+=[bank[:,2],bank[:,3],bank[:,:3].mean(1)]
    return torch.stack(out,1),audit.double()


@torch.no_grad()
def read(g,h,x,y,q,models,variants=INTERVENTIONS):
    anchor,nets=models
    maps=sim.maps(h,g)
    fields,info=zip(*(apply(anchor,nets,g,a,x,y,q[:,:,a],maps,True)for a in range(6)))
    out=[torch.stack(fields,1)]
    for var in variants:
        maps=sim.maps(h,g,var)
        vals=[apply(anchor,nets,g,a,x,y,q[:,:,a],maps,False)[0]for a in range(6)]
        out.append(torch.stack(vals,1))
    return torch.cat(out,2),torch.stack(info,1)


def confirm(d,n,buy):
    assert all(np.isfinite(v).all()for v in d.values())
    if buy:
        a=d["choice"]
        assert a.dtype==np.uint8 and a.shape==(n,len(ACTIONS))and a.max()<6
        assert (a[:,FIXED]==np.arange(6)).all()
        z=d["estimate"]
        assert z.shape==(n,6,CASE)
        assert np.array_equal(a[:,0],z[:,:,0].argmin(1))
    else:
        assert d["field"].shape==(n,6,len(READERS),16)
        assert d["field"].dtype==np.float64 and d["audit"].shape==(n,6,RESULTS)
        w=d["audit"][:,:,:rd.L*rd.K].reshape(-1,rd.K)
        assert w.min()>=0.
        np.testing.assert_allclose(w.sum(1),1.,atol=1.e-5)
        assert (d["field"][:,:,READERS.index("OldZero")]==0).all()
