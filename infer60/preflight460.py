"""Preflight on synthetic tensors. Run on the cluster before committing decisions."""
def check():
    from . import choose459 as c,layout458 as d,select460 as s,outcome462 as y,vfit447 as z,purge456 as p
    import torch,numpy as np
    print("layouts",len(d.layouts()))
    for f in (p,z,c):
     q=[v for i in range(8)for v in f.jobs(i)]
     assert len(q)==len(set(q))==len(f.METHODS)*6
     for seed in f.SEEDS:
      for mode in f.BUDGETS:
       assert len(set(i//4 for i in range(8)for a,b,e in f.jobs(i) if b==seed and e==mode))==1
    print("placement ok")
    torch.manual_seed(703)
    n,v=d.N,d.V
    d.N=20; d.V=5
    t=torch.rand(25,6,128,128);r={"basis":torch.rand(16,256,10),"loss":torch.rand(16,25,2),"spread":torch.rand(16,256,256),"errors":torch.rand(16,25,256)}
    z=c.features(r);q,w=c.patchloss(r)
    for key in c.METHODS:
     model=c.Value(key,t,z[key],q,w)
     a,b=model(t[:3])
     assert a.shape==(3,256,16) and b.shape==(3,2,16)
     (a.square().mean()+b.square().mean()).backward()
     print(key,"ok")
    assert all(u.shape==(5,2)for u in s.fixed(t[:5],r))
    rg=np.random.default_rng(792)
    m=rg.integers(0,16,(len(y.NAMES),3,45))
    y.cell(m,rg.random((45,16)),np.ones((150,45))/45,dict(split="toy",groups=30,region="whole",budget="steps"))
    print("action checks passed")
    d.N,d.V=n,v
if __name__=="__main__":check()
