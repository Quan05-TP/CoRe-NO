"""CPU functional checks. No history file is loaded."""
from threadpoolctl import threadpool_limits

def check():
    with threadpool_limits(1):
        from . import innovation as A, pencil as P
        import torch
        torch.set_num_threads(1)
        torch.manual_seed(84)
        controls=[torch.randn(16,4,235)for _ in range(3)]
        x0=torch.randn(9,75)*.06
        x0[0]=.3
        x=x0.clone()
        x[:4]+=0.5
        y=torch.randn(9,160)
        probe=A.geometry()["probe"][0]
        x1=x.clone()
        x1[:,probe]+=.11*torch.randn(len(x),8)
        for k in A.STYLES+P.NAMES:
         m=A.Net(k,controls)if k in A.STYLES else P.Reader(k,controls)
         p,q=m(x)
         obj=(A.loss if k in A.STYLES else P.loss)(p,y,q,m)
         obj.backward()
         assert torch.isfinite(obj)and all(v.grad is None or torch.isfinite(v.grad).all()for v in m.parameters())
         with torch.no_grad():
            p2,q2=m(x1)
            if k not in ("Direct","PlainDirect"):
                assert torch.equal(q[0],q2[0]),k
                for a,b in zip(m.map.features(x),m.map.features(x1)):
                    assert torch.equal(a,b)
                if k in ("Uncoupled","Prior"):assert torch.equal(p,p2)
                else:assert not torch.equal(p,p2)
            a=m(x[1:5])[0]
            assert (a-p[1:5]).abs().max()<.0003
         print(k,round(float(obj.detach()),5),round(float((p2-p).abs().mean().detach()),5),sum(v.numel()for v in m.parameters()),flush=True)


if __name__=="__main__":check()
