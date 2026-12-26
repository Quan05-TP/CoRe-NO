"""Rank-one propagation of the consequences of a requested report."""
import math
import numpy as np
import torch
from .transport import center,Queries


class Engine:
    def __init__(self,bank,device="cuda",dtype=torch.float64,k=6,t=4.,rate=.65):
        self.to=lambda x:torch.as_tensor(x,dtype=dtype,device=device)
        self.index=lambda x:torch.as_tensor(x,dtype=torch.long,device=device)
        self.bank=bank
        self.h=self.to(bank.transfer)
        self.r=self.to(bank.residual)
        self.device=device
        self.k=min(k,len(self.r))
        self.t=t
        self.rate=rate
        self.diag=self.r.diagonal(dim1=1,dim2=2)
        self.inst=bank.inst

    def sample(self,x,ask,mode,forced=None,cap=8):
        b=len(x)
        assert x.shape==(b,67)
        assert mode in ('Full','Prior','Within','Volume','Between','Pooled','Original','Inner','Spread','Uniform','Fixed')
        assert cap in (4,8)
        mu,sd=map(self.to,center(x))
        logit,ix=self.to(self.bank.posterior(x,self.t)).topk(self.k)
        prior=logit
        row=torch.arange(b,device=self.device)
        x0=(self.to(x)-mu)/sd
        pred=(self.h[ix]@x0[:,None,:,None]).squeeze(-1)
        var=self.diag[ix]
        cross=self.r[:,:288,288:][ix]
        used=torch.zeros((b,288),dtype=torch.bool,device=self.device)
        added=self.index(self.inst.new.astype(np.int64))
        past=[]
        if mode in ("Original","Inner","Spread"):
            forced=self.index(self.inst.spatial(mode))[None].expand(b,-1)
        if mode in ('Uniform','Fixed','Pooled'):assert forced.shape==(b,8)
        risk=[]
        for step in range(9):
            posterior=logit.softmax(1)
            yhat=(pred[:,:,288:]*posterior[:,:,None]).sum(1)
            total=((var[:,:,288:]+(pred[:,:,288:]-yhat[:,None])**2)*posterior[:,:,None]).sum((1,2))
            risk.append(total)
            if step==0:initial=yhat
            if step==8:break
            p=prior.softmax(1) if mode=='Prior' else posterior
            cen=pred-(pred*p[:,:,None]).sum(1,keepdim=True)
            vv=var[:,:,:288].clamp_min(1.e-14)
            den=(p[:,:,None]*(vv+cen[:,:,:288]**2)).sum(1)
            within=(p[:,:,None,None]*cross).sum(1)
            between=(p[:,:,None]*cen[:,:,:288]).transpose(1,2)@cen[:,:,288:]
            score=((within+between)**2).sum(2)/den
            if mode=='Within':
                score=(p[:,:,None]*(cross*cross).sum(3)/vv).sum(1)
            if mode=='Between':score=(between**2).sum(2)/den
            if mode=='Volume':score=den
            score.masked_fill_(used,-math.inf)
            if cap<8:
                forbidden=((used*added[None]).sum(1)>=cap)[:,None]&added[None].bool()
                score.masked_fill_(forbidden,-math.inf)
            j=score.argmax(1)if forced is None else forced[:,step]
            used[row,j]=True
            new=(ask(j)-mu)/sd
            col=self.r[ix,j[:,None],:]
            if step:
                prev=torch.stack(past,-1)
                col=col-(prev@prev[row,:,j,:,None]).squeeze(-1)
            d=var[row,:,j].clamp_min(1.e-14)
            a=col/d.sqrt()[:,:,None]
            z=(new-pred[row,:,j])/d.sqrt()
            logit=logit-self.rate*(.5*torch.log(d)+2.5*torch.log1p(.25*z*z))
            pred=pred+a*z[:,:,None]
            var=var-a*a
            cross=cross-a[:,:,:288,None]*a[:,:,None,288:]
            past.append(a)
        return torch.cat([initial*sd,yhat*sd,torch.stack(risk,-1)*sd**2],1)

    @torch.no_grad()
    def evaluate(self,data,mode,batch=96,design=None,cap=8):
        assert data.shape[1]==355
        records=[]
        paths=[]
        for j in range(0,len(data),batch):
            v=data[j:j+batch]
            reveal=Queries(self.to(v[:,67:]))
            forced=self.index(design[j:j+batch])if design is not None else None
            a=self.sample(v[:,:67].astype(float),reveal.ask,mode,forced,cap)
            records.append(a.cpu().numpy())
            paths.append(reveal.design().cpu().numpy())
        rec=np.concatenate(records)
        assert np.isfinite(rec).all()
        return rec,np.concatenate(paths)


def pooled(bank):
    # One common sequence maximizes the mean training-law gain.
    v=bank.residual.copy()
    p=np.exp(bank.logprior)
    seen=[]
    for _ in range(8):
        cross=v[:,:288,288:]
        den=v.diagonal(axis1=1,axis2=2)[:,:288].clip(1e-12)
        gain=p@((cross**2).sum(2)/den)
        gain[seen]=-np.inf
        j=np.argmax(gain)
        a=v[:,:,j]/np.sqrt(den[:,j,None])
        v-=a[:,:,None]*a[:,None,:]
        seen.append(j)
    return np.array(seen)
