"""Differentiable reference layer. One target per episode, always the last block.

The response dictionary is provided by the caller, not built from target truth.
Each F,B row is the integrated sensor functional divided by its error scale;
y is the whitened residual reading. Pad missing sensors with zero rows in all
three tensors. No cross-episode reuse of private coordinates. Use fp32/64.
"""
import torch


def posterior(F,B,y,p,q):
    """Inputs [batch,domains,m,r], [batch,domains,m,l], [batch,domains,m,1],
    [batch,n_query,r], [batch,n_query,l]. Returns zero-mean correction and
    private and transferable contributions to the diagonal query variance.
    """
    if F.ndim!=4 or F.shape[:3]!=B.shape[:3] or (*F.shape[:3],1)!=y.shape:
        raise ValueError('Inconsistent sensor shapes')
    if F.dtype not in (torch.float64,torch.float32):
        raise ValueError('Disable mixed precision for the linear algebra')
    make_eye=lambda d: torch.eye(d,device=F.device,dtype=F.dtype)
    # Eliminate each private latent. Accumulate a positive-semidefinite Gram
    # without subtracting nearly equal matrices.
    D=torch.linalg.cholesky(make_eye(B.size(-1))+B.mT@B)
    T=torch.cholesky_solve(B.mT@F,D)
    residual=F-B@T
    J=make_eye(F.size(-1))+(residual.mT@residual+T.mT@T).sum(dim=1)
    g=(residual.mT@y).sum(dim=1)
    C=torch.linalg.cholesky(J)
    pe=p-q@T[:,-1]
    local=torch.cholesky_solve(B[:,-1].mT@y[:,-1],D[:,-1])
    mu=q@local+pe@torch.cholesky_solve(g,C)
    def diagonal(chol,M):
        return torch.linalg.solve_triangular(chol,M.mT,upper=False).square().sum(-2)
    return mu.squeeze(-1),diagonal(D[:,-1],q),diagonal(C,pe)


def selftest():
    torch.set_num_threads(1)
    torch.manual_seed(20261213)
    def normal(*shape):
        return torch.randn(*shape,dtype=torch.float64,requires_grad=True)
    F,B,y,p,q=inputs=[normal(*s) for s in [(2,4,5,4),(2,4,5,3),(2,4,5,1),(2,8,4),(2,8,3)]]
    mu,private,shared=posterior(*inputs)
    # Materialize the dense reference only for verification.
    A=torch.stack([torch.cat([F[i].reshape(20,4),torch.block_diag(*B[i])],dim=1) for i in range(2)])
    M=torch.cat([p,torch.zeros(2,8,9,dtype=p.dtype),q],-1)
    J=A.mT@A+torch.eye(A.size(-1),dtype=F.dtype)
    mean=(M@torch.linalg.solve(J,A.mT@y.reshape(2,20,1))).squeeze(-1)
    var=(M*torch.linalg.solve(J,M.mT).mT).sum(-1)
    errors={}
    def verify(tag,x1,x2):
        torch.testing.assert_close(x1,x2,rtol=1e-9,atol=1e-10)
        errors[tag]=float((x1-x2).abs().max().detach())
    verify("mean",mu,mean)
    verify("variance",private+shared,var)
    v1=torch.autograd.grad(mu.square().mean()+(private+shared).mean(),inputs)
    v2=torch.autograd.grad(mean.square().mean()+var.mean(),inputs)
    for tag,a,b in zip("FBypq",v1,v2):
        verify("backward_"+tag,a,b)
    with torch.no_grad():
        for i,v in enumerate(posterior(F[:,[2,0,1,3]],B[:,[2,0,1,3]],y[:,[2,0,1,3]],p,q)):
            verify(f"permutation{i}",v,(mu,private,shared)[i])
        def down(v):
            return (v[:,::2]+v[:,1::2])*.5
        verify("query_restriction",posterior(F,B,y,down(p),down(q))[0],down(mu))
        verify("private_floor",posterior(F[:,2:],B[:,2:],y[:,2:],p,q)[1],private)
        F[:,-1]=0
        B[:,-1]=0
        y[:,-1]=0
        verify("no_target_sensor",posterior(F,B,y,p,q)[1],q.square().sum(-1))
    return dict(scope="Float64 CPU random matrix checks, no trained neural encoder or PDE scores.",
                torch_version=str(torch.__version__),errors=errors,max_abs=max(errors.values()))


if __name__=="__main__":
    import sys,json
    from pathlib import Path
    result=selftest()
    if sys.argv[1:]==["--write"]:
        (Path(__file__).resolve().parents[2]/"outputs"/"general-layer.json").write_text(
            json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2))
