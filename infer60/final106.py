"""Sealed readout of paid requests. Inference has no answer file access."""
from pathlib import Path
import sys,torch,time
from . import state105 as s,operator105 as op,transfer104 as loc,donor106 as donor
from . import packet96 as d,common96 as c,bridge89 as b,controls85 as ctrl
from . import reconcile98 as r,speed98 as speed
from .registry import ar
from .design80 import ctr,rms

MAIN="H106_Observable"
CLASSIC=("AKRcap","Trace","TraceJ0","Kriging")
INPUTS=(*donor.NAMES,*CLASSIC)
REUSE=("Replay","Propagate","NoState","NoScale")
NAMES=tuple("H106_"+k for k in op.MATCH)+tuple("Back_"+k for k in loc.SPATIAL)+tuple(
      "Reuse_"+k+"_"+j for k in INPUTS for j in REUSE)
PRIOR=tuple(f"Kernel_{k}"for k in s.kernels.NAMES)+tuple(
      f"Wave_{k}"for k in s.front.NAMES)
assert len(set(NAMES))==len(NAMES) and MAIN==NAMES[0]


def inputs(x,linear,donors):
    # Ordinary kriging and Trace are run on historical packets and
    # current requests in the same coordinate convention.
    z,unit=x[:2]
    akr=z[:,:,0,4]*unit[...,None]
    # The local AKR contrast is capped at 1.35. Unmodified AKR is also evaluated.
    a=[akr]+[linear[:,:,ctrl.BASIC.index(k)].double() for k in CLASSIC[1:]]
    return torch.cat((donors,torch.stack(a,2)),2)


def cache(layer,unit,g):
    return {k:op.conditional(layer[k]["z"],layer[k]["v"],layer[k]["length"],unit,g)
            for k in s.BRANCHES}


def combine(g,lin,aux,exterior,views,donors):
    x,f,fd,t,p,hint=c.restore(aux)
    unit=x[1][:,20:]
    linear=lin["legacy"]
    level=lin["level"][...,c.LEVEL,None,None]
    all0=inputs(x,linear,donors)
    out=[]
    for j,k in enumerate(INPUTS):
        cand=all0[:,:,j]
        raw,ds=b.evaluate(x,g,linear,f,fd,t,cand)
        field=op.spatial(x,g,linear,raw,ds,aux["pred"],exterior["kernel"],exterior["details"],cand)
        basic=field[0]
        if k=="Chart81":
            primary,W=op.answer(views,field,unit,g)
            cols=field[3]
            more=field[-1]
        # Every option gets its own forecast on the exterior, the same
        # spatial evidence and identical propagation fits. No access to
        # the outputs of any other learned model is required.
        out.extend((basic,op.component(views["free"],basic),op.component(views["free"],basic,1),
                      op.component(views["frozen"],basic)))
    matched=ctr(torch.stack(out,2))
    torch.testing.assert_close(primary[:,:,0],matched[:,:,REUSE.index("Propagate")+
                len(REUSE)*INPUTS.index("Chart81")],atol=0.,rtol=0.)
    ans=ctr(torch.cat((primary,cols,matched),2))+level
    assert ans.isfinite().all() and ans.shape[2:]==(len(NAMES),16)
    return dict(pred=ans,diagnostic=W,spatial=more)


def artifacts(path,row,i):
    group,tag,g,n,t,sha=row
    def get(role,slot=None,clk=None):
        f=d.path(path,group,tag,role,slot,clk)
        m,x=d.load(f,c.LOCK,sha)
        if slot is not None:assert slot==m["slot"] and clk==m["clock"]
        return m,c.as_torch(x,"cpu")
    lin,aux,ext=[get(k)[1]for k in ("linear","common","exterior")]
    views=cache({k:get(k)[1]for k in s.BRANCHES},aux["unit"][:,20:],g)
    for clk in d.CLOCKS:
        f=d.path(path,group,tag,"last",i,clk)
        if d.done(f,c.LOCK,sha):continue
        a,u=get("donor",i,clk)
        b0,z=get("neural",i,clk)
        assert tuple(a["names"])==donor.NAMES
        ref=z["pred"][:,:,[b0["names"].index("N81_"+k)for k in donor.NAMES]]
        ratio=(u["proxy"][:,20:]-ref).abs().amax()/ref.abs().amax().clamp_min(1.e-22)
        assert ratio<.005,(tag,clk,float(ratio))
        tick=time.time()
        values=combine(g,lin,aux,ext,views,u["proxy"])
        elapsed=time.time()-tick
        d.write(f,c.LOCK,sha,values,names=NAMES,details=op.INFO,fields=loc.INFO,slot=i,
                clock=clk,seconds=elapsed,difference=float(ratio))


@torch.no_grad()
def run(root,slot,home):
    assert root==c.ROOT
    torch.set_num_threads(2)
    begin=time.time()
    for row in d.plans(home):
        artifacts(home/root,row,slot)
        print("ready",row[1],slot,round(time.time()-begin,2),flush=True)
    print("end","last",slot,flush=True)


if __name__=="__main__":
    dest,k,home=sys.argv[1:]
    run(dest,int(k),Path(home))
