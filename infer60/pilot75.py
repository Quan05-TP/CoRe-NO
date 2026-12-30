"""Exploration on released data only. No H75 sensor access."""
from pathlib import Path
import sys,numpy as np,torch
from . import shell75 as op,store74 as db,score74 as old,layout74 as l
from .registry import ar,table
from reach53.budget import configure
KEY="be96c6086a6974293e863992439f41f5c11f1df5d786f390334d1ce84e291f68"


def test(g,device):
    h=torch.randn(2,4060,dtype=torch.float32,device=device)
    p=torch.randn(2,8,27,dtype=torch.float32,device=device)
    past=op.fit(g,h)
    a=op.buy(g,past,p)
    pilot=op.bank(g,-1,device)
    for j in range(3):
        b=op.bank(g,j,device)
        assert (b.var<=pilot.var+2.e-7).all()
        extra=torch.randn(2,8,48,dtype=torch.float32,device=device)
        v=torch.cat((p,extra),-1)
        x=b.features(v)
        torch.testing.assert_close(x[...,:8],pilot.features(p))
        u=b.response(x)
        torch.testing.assert_close(u.sum(-1),torch.zeros_like(u[...,0]),atol=1.e-6,rtol=1.e-5)
        signed=op.read(g,j,past,v)
        inv=op.read(g,j,past,-v)
        for k in signed:
            torch.testing.assert_close(signed[k],-inv[k])
            assert signed[k].isfinite().all()
    print("checked",g,len(op.LAWS),flush=True)


@torch.no_grad()
def run(home,g,device="cpu"):
    configure()
    test(g,device)
    book=old.card(home,"field",KEY)[0]
    ten=lambda x:torch.as_tensor(x,device=device)
    for p in db.SIM:
        def get(k):return ten(db.data(home,"field",book,p,1,g,k))
        history=get("history")
        free=get("pilot")
        h=op.fit(g,history)
        choice=op.buy(g,h,free)
        v=get("extra")
        labels=op.center(get("answer"))
        q=[op.read(g,j,h,torch.cat((free,v[:,:,j]),-1))for j in range(3)]
        for name,a in choice.items():
            y=torch.stack([b[name]for b in q],2)
            den=op.rms(labels).sum()
            cost=op.rms(y-labels[:,:,None])
            pick=cost.gather(-1,a[...,None]).squeeze(-1)
            fixed=cost.sum((0,1))/den
            print(p,g,name,*[round(float(x),6)for x in (*fixed,pick.sum()/den,cost.amin(-1).sum()/den)],flush=True)
    print("end",g,flush=True)


if __name__=="__main__":
    path,g=sys.argv[1:]
    run(Path(path),int(g))
