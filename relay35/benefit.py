"""Reproduce paired outcomes of actually disclosing the final eight values."""
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from sklearn.metrics import roc_auc_score
from aperture32 import data as D,gaussian as G
from . import study,source,martingale


def diagnostic(y,p,b,d,z):
    ref=G.rms(y)
    after=G.rms(y-p)
    before=G.rms(y-b)
    w=(after<before)
    u=p-b
    h=y-b
    num=G.rms(d).clip(1.e-12)
    grad=np.mean(d*h,1)/before.clip(1.e-12)
    cross=np.mean(u*h,1)/before.clip(1.e-12)
    pred=np.mean(d*u,1)
    def auc(criterion,measure):
        if len(set(criterion))<2:return .5
        return roc_auc_score(criterion,measure)
    return dict(n=len(y),base=100.*(1.-before.mean()/ref.mean()),
        refined=100.*(1.-after.mean()/ref.mean()),
        gain=100.*(1.-after.mean()/before.mean()),win=w.mean(),
        alignment=(cross/G.rms(u).clip(1.e-12)).mean(),
        directionalCos=(grad/num).mean(),predictedSize=num.mean(),
        turnAUC=auc(cross>0.,pred),benefitAUC=auc(w,pred),
        errorAUC=auc(w,z),successAUC=auc(after<ref,-z),
        strongWin=(after<.85*before).mean(),
        upper=100.*(1.-np.minimum(before,after).mean()/before.mean()))


@torch.no_grad()
def analyze(args,path,dest,models,seed=3509681,device="cpu"):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    test=list(source.released(args[2]))
    x=np.concatenate([t for label,(t,y),g in test])
    cols=D.I.CORE
    offsets=np.cumsum([len(g)for label,t,g in test])[:-1]
    with threadpool_limits(1):
        for k in models:
            net=martingale.Reader(k).eval().to(device)
            if not net.open:continue
            f=path/(k+'_'+str(seed)+'.pt')
            states=torch.load(f,map_location=device,weights_only=True)["states"]
            for b,s in states.items():
                net.load_state_dict(s,strict=True)
                data=[]
                for t in torch.as_tensor(x,device=device).split(384):
                    p,(_,base,f,n,m,grad,z)=net(t)
                    data.append(torch.cat([p[:,cols]/40.,base[:,cols]/40.,grad,z[:,None]],1).cpu().numpy())
                for (panel,(xx,y),g),v in zip(test,np.split(np.concatenate(data),offsets)):
                    p,base,grad,z=np.split(v.astype(float),[16,32,48],axis=1)
                    vals=diagnostic(y[:,cols].astype(float),p,base,grad,z[:,0])
                    rows.append(dict(model=k,seed=seed,budget=b,panel=panel,**vals))
                print("benefit",k,b,*[round(q["gain"],2)for q in rows[-len(test):]],flush=True)
    G.save(dest,rows)
