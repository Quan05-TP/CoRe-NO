"""Apply every reader and its real training loss to simulation draws only."""
import torch,sys,time,gc
from pathlib import Path
from . import compare as C,supply as S

def smoke(sim,cross,device="cpu",names=None):
    torch.manual_seed(753418)
    tic=time.monotonic()
    for mode in C.MODES:
        d=S.small(sim,cross,mode,device=device,limit=256)
        g=torch.Generator(device=device).manual_seed(932632)
        for arm in (names or C.NEURAL):
            m=C.build(arm,mode,d).to(device)
            rows,loss=C.tasks(arm,d)
            (z,y,s),size=C.F.bundle(rows,1,arm)
            idx=S.draw(size,C.BATCH,g,6)
            z,y,s=z[idx],y[idx],s[idx]
            cost=loss(m,z,y)if loss else C.F.op.objective(C.F.forward(m,z),y)
            cost.backward()
            if not torch.isfinite(cost)or not all(
                torch.isfinite(p.grad).all()for p in m.parameters()if p.grad is not None):
                raise ValueError("gradient "+arm)
            m.eval()
            with torch.no_grad():
                many=C.F.evaluate(m,z)
                one=C.F.evaluate(m,z[32:33])
                torch.testing.assert_close(many[32:33],one,atol=.00015,rtol=.0001)
                if many.shape!=(C.BATCH,16)or not torch.isfinite(many).all():raise ValueError(arm)
                if C.H.native(arm):
                    t,v=m.expand(z)
                    if not torch.equal(t[:,C.H.S.IDS[mode]],z)or not (v.sum(1)==75).all():
                        raise ValueError(mode)
                    b=m.net(torch.where(v,t,torch.nan),v)
                    torch.testing.assert_close(many,b,rtol=.0001,atol=.0001)
            print(mode,arm,len(size),round(float(cost.detach()),4),round(time.monotonic()-tic,1),flush=True)
            del m,rows,cost,z,y,s
        del d
        gc.collect()
    print("checked",len(names or C.NEURAL)*len(C.MODES),device)

if __name__=="__main__":
    torch.set_num_threads(1)
    smoke(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],sys.argv[4:]or None)
