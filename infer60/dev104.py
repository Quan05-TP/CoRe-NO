"""Check all spatial options on previously opened records, separately by seed."""
import time,torch,sys
from pathlib import Path
from . import resolve_dev88 as d,history88 as net,bridge89 as b,rule84 as r,opened80 as old
from . import transfer104 as s,review98 as audit,reconcile98 as rec
from .registry import table
from .design80 import rms,ctr


def estimates(home,n,g,args,slot,clock,core):
    x,g,k,f,u,t=args
    chart=net.read(home/"history88a",n,g,slot,clock)
    raw,ds=b.evaluate(*args,chart)
    z,w=core
    return s.spatial(x,g,k,raw,ds,z,*w,chart),raw


@torch.no_grad()
def run(root,home,slot,count):
    torch.set_num_threads(2)
    t=time.time()
    out=[]
    for n,g,args,dc,y in d.setup(home):
        z,v=audit.profiles(home,n+str(g),len(y))
        state=rec.profiler(z,v,args[0][1][:,20:])
        kn=d.tensors(home/"spectral102a"/f"{n}{g}.npz","pred","diag")
        core=r.solve(*args[0])[0],kn
        for clock in ("early","fixed","time"):
            (pred,diag),raw=estimates(home,n,g,args,slot,clock,core)
            chosen="Stable"if g==14 else"Coherent"
            def apply(q):
                return rec.apply(state,q)[0][:,:,rec.ROLES.index(chosen)]
            ans=torch.cat((pred,raw[:,:,:1],apply(pred[:,:,0])[:,:,None],apply(raw[:,:,0])[:,:,None]),2)
            names=s.SPATIAL+("Base","Linked","BaseLinked")
            e,full=old.ratios(ans+dc[...,None,None],y)
            for j,k in enumerate(names):
                out.append(dict(slot=slot,clock=clock,panel=n,gap=g,name=k,error=e[j],full=full[j],
                    **{a:float(diag[...,b].mean())for b,a in enumerate(s.INFO)}))
            if clock=="early":
                print(n,g,*["%.4f"%e[j] for j in (-3,0,1,4,5,7,10,-1,-2)],names[e.index(min(e))],
                      "%.4f"%min(e),round(time.time()-t,1),flush=True)
    table(root/f"dev{slot}.csv",out)
    print("end",slot,flush=True)


if __name__=="__main__":
    root,home,i,t=sys.argv[1:]
    run(Path(root),Path(home),int(i),int(t))
