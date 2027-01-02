"""Pooled versus separated spaces, with no label supplied to either."""
import torch
from pooled553 import estimate
from orbit550 import learn,describe
from verify552 import verify
from project521 import expand

def check():
    verify()
    torch.set_num_threads(4)
    torch.manual_seed(1553)
    src=torch.randn(4800,32,320,dtype=torch.complex64)
    aug=expand(src)
    for fold in (0,1,2,3,4):
        take=torch.arange(len(src))%4!=fold
        u,m=estimate(src[take],aug[take])
        groups,n=learn(src[take],aug[take])
        assert m==n
        print(fold,describe(groups),describe([u]),flush=True)
        assert [len(v)for v in u]==[10,9]
        for Q in groups:
            for v,w in zip(Q,u):
                assert (v@w.T@w-v).abs().max()<.003
        for j in (0,1):
            s=torch.cat([g[j]for g in groups])
            assert int(torch.linalg.matrix_rank(s))==len(u[j])
    print('five paired pooled span checks passed',flush=True)
if __name__=='__main__':check()
