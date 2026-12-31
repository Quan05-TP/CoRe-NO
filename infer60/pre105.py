"""Run on source rows and degenerate artificial signals only."""
import sys,time,torch
from pathlib import Path
from . import state105 as s, common96 as c, packet96 as d,source74 as src, speed98 as speed
from .design80 import rms,ctr
from reach53.budget import configure


def examples(home,g,i):
    h,q,_=src.fetch(home,i,"field",g,0)
    h=h[:6].clone()
    v=q[:6,:1].repeat(1,3,1).clone()
    h[0].zero_()
    v[0].zero_()
    h[1].fill_(1000.)
    v[1].fill_(1000.)
    h[2].fill_(.5)
    v[3].fill_(.25)
    v[4:,1:]*=-2.
    h[5]=h[4]
    v[5,0]=v[4,0]
    v[5,1:]*=-4.
    return h,v


def compare(z):
    assert z.isfinite().all()
    return float((z[4,0]-z[5,0]).abs().amax()/z[4,0].abs().amax().clamp_min(1.e-19))


@torch.no_grad()
def run(home,i):
    configure()
    assert torch.cuda.device_count()==1
    clk="time"if i else "fixed"
    model=c.base_model(home,i,clk,speed.KEYS,"cuda",True)
    g=(14,4)[i]
    h,q=examples(home,g,i)
    print("start",h.shape,q.shape,flush=True)
    lin=c.linear(h,q,g)
    aux=c.common(h,q,g)
    print("common",len(c.NAMES),compare(aux["pred"]),flush=True)
    keys,obj=c.combine(model,h,q,g,lin,aux)
    print("neural",len(keys),len(set(keys)),compare(obj['pred']),flush=True)
    z=c.c.raw(h,q,g,model[0],lin["legacy"],batch=6)
    print("legacy",len(c.c.NAMES),compare(z),flush=True)
    assert z.isfinite().all() and len(set(c.c.NAMES))==z.size(2)==len(c.c.NAMES)
    for mode in ("exterior","base","free","frozen"):
        out=s.fit(h,q,g,mode)
        if mode=="exterior":
            print("spatial",compare(out["kernel"][:,20:]),compare(out["edge"][:,20:]))
        else:
            state=s.free.profile(out['z'],out['v'],out["length"],q.cpu(),g)
            print("state",mode,compare(state[0]),compare(state[1]),flush=True)
    print("end",i,flush=True)


if __name__=="__main__":
    dest,home,slot=sys.argv[1:]
    run(Path(home),int(slot))
