"""Check trajectories on both eager and graph-captured integrators."""
from .rolls import Box,odd
import torch,sys

def run(n=64):
    torch.set_num_threads(1)
    s=torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        b=Box(128,n,4515034,dt=1./48)
        q=b.state.clone()
        graph=torch.cuda.CUDAGraph()
        c=b.step(b.step(q))
        with torch.cuda.graph(graph,stream=s):
            b.state.copy_(b.step(b.step(b.state)))
        graph.replay()
        print("initial",float((c-b.state).abs().amax()),flush=True)
        for k in range(11):
            if k:
                for _ in range(208):
                    graph.replay()
            for name,z in [("graph",b.state),("eager",c)]:
                a=torch.fft.irfft2(z)
                vel=torch.fft.irfft2(z[:,:1]*b.v)
                T=b.frame(z)
                ok=torch.isfinite(T).flatten(1).all(1)
                print(name,k,int(ok.sum()),float((a-odd(a))[ok].abs().amax()),float(vel[ok].abs().amax()),
                      float(T[ok].abs().amax()),float(z[ok,...,0].abs().max()),flush=True)
            if k<10:
                for _ in range(416):
                    c=b.step(c)
if __name__=="__main__":
    run()
