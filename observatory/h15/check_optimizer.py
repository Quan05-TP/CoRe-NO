"""Check fused update and CUDA graph replay against a zeroed eager gradient."""
import torch
from . import fit,reader,protocol as P,operator as op

def check(name,arm,steps=32):
    import copy
    fit.seedall(16920)
    z=torch.randn(2048,75,device="cuda")
    y=torch.randn(2048,16,device="cuda")*.3
    m=reader.make(name,arm,dict(fit=[(z,y)])).cuda()
    ref=copy.deepcopy(m)
    opt=lambda a:torch.optim.AdamW(a.parameters(),lr=P.RATE,weight_decay=.001,fused=True)
    a,b=opt(m),opt(ref)
    g=torch.Generator(device="cuda").manual_seed(503)
    t=fit.sample([len(z)],P.BATCH*steps,g).view(steps,-1)
    ids=t[0].clone()
    def run(net):
        loss=op.objective(net(z.index_select(0,ids)),y.index_select(0,ids))
        loss.backward()
        return loss
    for i in range(3):
        a.zero_grad(set_to_none=True)
        run(m)
    a.zero_grad(set_to_none=True)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):u=run(m)
    graph.replay()
    worst=0.
    for i in range(steps):
        ids.copy_(t[i])
        graph.replay()
        a.step()
        b.zero_grad(set_to_none=True)
        v=run(ref)
        b.step()
        worst=max(worst,float((u-v).abs()))
    with torch.no_grad():
        x=ref(z[:P.BATCH])
        y=m(z[:P.BATCH])
        diff=float((y-x).norm()/x.norm())
    print(name,arm,steps,worst,diff,flush=True)
    if diff>5.e-4 or worst>2.e-5:raise ValueError("CUDA graph diverged")
if __name__=="__main__":
    import sys
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in P.PLANS:
            for arm in (sys.argv[1:] or P.NEURAL):check(name,arm)
    print("OPTIMIZER VERIFIED",flush=True)
