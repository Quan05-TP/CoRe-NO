"""Development-only tests of whether the decoder uses new information."""
import numpy as np
import torch
from . import blocks as B, pilot as J, transport as T,waves as W,response as R


@torch.no_grad()
def compare(net,x,m,provider=None):
    device=next(net.parameters()).device
    net.eval()
    z=torch.as_tensor(x[:,:355],device=device)
    prefix=z[:,:67]
    _,_,a,ref,scale=net.enc(prefix)
    for mode in ("Block","Open","Original","Spread"):
        fixed=None
        if mode in ("Original","Spread"):
            j=0 if mode=="Original"else 4
            fixed=torch.tensor([j,j+1],device=device)[None].expand(len(x),-1)
        options=[("New",z[:,67:]),("Copy",ref)]
        if provider is not None:
            b=provider(prefix)
            v=b.ref+b.mean[:,:288]*b.scale
            options.extend([("Estimated",v),("Reflected",2*v-z[:,67:])])
        for tag,r in options:
            query=T.Queries(r)
            f,g,u,_=B.observe(net,prefix,query.ask,mode,fixed)
            sites=query.design()
            if tag=="New":
                real=sites
                before=J.summary(x[:,355:],f[:,0].cpu().numpy(),m)
                if mode=="Block":print("Before",before.round(6),flush=True)
                # Completely mask every unrequested report and recompute.
                clean=torch.full_like(r,float("nan")).scatter_(1,sites,r.gather(1,sites))
                trace=T.Queries(clean)
                pred,g0,_,_=B.observe(net,prefix,trace.ask,mode,fixed)
                torch.testing.assert_close(real,trace.design())
                torch.testing.assert_close(f,pred)
            overlap=(real[...,None]==sites[:,None,:]).any(2).float().mean()
            vals=J.summary(x[:,355:],f[:,-1].cpu().numpy(),m)
            print(mode,tag,vals.round(6),round(float(overlap),3),flush=True)


def run(base,name="blockA",device="cuda"):
    torch.set_num_threads(2)
    x,m=W.load(base/"physics",1)
    net=B.Block().to(device)
    net.load_state_dict(torch.load(base/(name+".pt"),map_location=device,weights_only=True))
    provider=R.Effect().to(device)
    provider.load_state_dict(torch.load(base/"pilotA.pt",map_location=device,weights_only=True))
    compare(net,x,m,provider.eval())
