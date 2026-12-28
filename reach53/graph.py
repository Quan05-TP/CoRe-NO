"""Batch replay on a single GPU with one frozen reader. No target-time fitting."""
import torch
from .predict import outcomes,BATCH


def dummy(device,batch,sample):
    g=torch.Generator(device=device).manual_seed(532110+sample)
    x=torch.randn((batch,84),generator=g,device=device)
    # Code zero and a second valid geometry. Durations are positive.
    x[:,75:]=1.
    x[:,75]=sample
    ok=torch.ones((batch,75),dtype=torch.bool,device=device)
    if sample:ok[:,::5]=False
    x[:,:75].masked_fill_(~ok,0.)
    lag=torch.arange(batch,device=device)%3
    return x,ok,lag


class Forward:
    """Stage input copies and copy results out before reusing graph storage."""
    @torch.no_grad()
    def __init__(self,net,risk,batch=BATCH):
        self.net=net
        self.risk=risk
        self.batch=batch
        self.device=next(net.parameters()).device
        if self.device.type!="cuda":raise ValueError("CUDA execution required")
        self.args=dummy(self.device,batch,0)
        s=torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(4):
                outcomes(net,*self.args,risk)
        s.synchronize()
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=s):
            self.out=outcomes(net,*self.args,risk)
        # Guard against constant capture on the same, then a changed, packet.
        for sample in (0,1):
            q=dummy(self.device,batch,sample)
            y=outcomes(self.net,*q,risk)
            a=self(*q)
            for v,w in zip(y,a):
                if v is not None:
                    torch.testing.assert_close(v,w,rtol=1.e-5,atol=1.e-6)
        torch.cuda.synchronize()

    @torch.no_grad()
    def __call__(self,data,mask,lead):
        if len(data)!=self.batch:
            return outcomes(self.net,data,mask,lead,self.risk)
        for a,b in zip(self.args,(data,mask,lead)):
            a.copy_(b)
        self.graph.replay()
        y,r=self.out
        return y.clone(),r.clone()if self.risk else None

    @torch.no_grad()
    def run(self,data,mask,lead):
        y=data.new_empty(len(data),16)
        r=data.new_empty(len(data),3,3)if self.risk else None
        for i in range(0,len(data),self.batch):
            j=slice(i,i+self.batch)
            if len(data[j])!=self.batch:
                u,v=outcomes(self.net,data[j],mask[j],lead[j],self.risk)
            else:
                for a,b in zip(self.args,(data[j],mask[j],lead[j])):a.copy_(b)
                self.graph.replay()
                u,v=self.out
            y[j].copy_(u)
            if self.risk:r[j].copy_(v)
        return y,r
