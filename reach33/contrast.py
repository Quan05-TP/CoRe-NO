"""Range and time controls on H29 Roll. Six-fold development diagnostics."""
import csv,json
import numpy as np
from pathlib import Path
from threadpoolctl import threadpool_limits
from . import aperture
from aperture32 import data as D, gaussian as G


def fields(crop):
    dst=[]
    i,j,t=D.GRID.T
    for f in aperture.windows(crop):
        x=f[...,4+t,i,j]
        y=f[...,6,8:12,8:12]-f[...,5,8:12,8:12]
        d=f[...,4,8:12,8:12]-f[...,3,8:12,8:12]
        y=y.reshape(*x.shape[:-1],16)
        d=d.reshape(*x.shape[:-1],16)
        # The privileged probe takes the central increment through t=0.
        dst.append(np.concatenate([x,y,d],-1))
    a=np.asarray(dst)
    assert a.shape==(96,8,4,4,365)
    return a


def features(x,grid):
    v=x.astype(float)
    levels=v-v.mean(1,keepdims=True)
    index={tuple(q):k for k,q in enumerate(grid)}
    pairs=[(k,index[i,j,t-1])for k,(i,j,t)in enumerate(grid)if (i,j,t-1)in index]
    u,w=np.array(pairs).T
    rate=v[:,u]-v[:,w]
    # Equalize the average of the two blocks on each history.
    s=G.rms(rate).clip(1.e-7)
    a=G.rms(levels).clip(1.e-7)
    return np.concatenate([levels/a[:,None],rate/s[:,None]],1),s[:,None]


def crossfit(x,y,groups,grid,ridge):
    z,s=features(x,grid)
    t=y/s
    pred=np.zeros(y.shape)
    # Train separately by width and section with data from five other
    # runs. This is a privileged in-domain diagnostic, not a competitor.
    mom=z.T@z
    cross=z.T@t
    for key in range(6):
        mask=groups==key
        a=mom-z[mask].T@z[mask]
        b=cross-z[mask].T@t[mask]
        w=np.linalg.solve(a+np.eye(len(a))*ridge*(~mask).sum(),b)
        pred[mask]=(z[mask]@w)*s[mask]
    return pred


def summarize(v,k,axis,width,p):
    y=v[:,333:349]
    err=G.rms(p-y)
    ref=G.rms(y)
    profile=(100.-100.*err.reshape(6,-1).mean(1)/ref.reshape(6,-1).mean(1))
    return dict(arm=k,section=axis,width=width,**G.stats(y,p),
                run_min=profile.min(),run_max=profile.max(),positive=int((profile>0.).sum()),
                **{"run"+str(i):r for i,r in enumerate(profile)})


def windows(a):
    for k,w in enumerate(aperture.WIDTHS):
        for j,label in enumerate("HV"):
            v=a[:,:,k,j*2:j*2+2].reshape(-1,a.shape[-1])
            assert len(v)==1536
            yield label,w,v


def diagnostics(crop,dest):
    with threadpool_limits(1):
        a=fields(crop)
        rows=[]
        for label,w,v in windows(a):
            x,y,d=np.split(v,[333,349],1)
            groups=np.repeat(np.arange(6),256)
            pred=dict(Hold=np.zeros_like(y),InteriorRate=d)
            for layout,idx in (("fixed",D.FIXED),("all",np.arange(333))):
                for r in (.003,.1,1.):
                    pred[layout+str(r)]=crossfit(x[:,idx],y,groups,D.GRID[idx],r)
            rows.extend(summarize(v,key,label,w,p)for key,p in pred.items())
            print(label,w,*[round(float(m["skill"]),2)for m in rows[-8:]],flush=True)
        G.save(dest,rows)


def reader(style):
    from . import study
    if style.startswith("H31"):
        net=study.R.learn.model(style[3:])[0]
    elif style=="Regress":
        from aperture32 import nonlinear
        net=nonlinear.Reader(style,None,D.FIXED)
    elif style in study.I.STYLES:net=study.I.Net(style)
    else:
        from . import pencil
        net=pencil.Reader(style)
    return net


def predictions(crop,folder,dest):
    from . import study
    import torch
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    a=fields(crop)
    x=torch.as_tensor(a[...,D.FIXED].reshape(-1,75),device="cuda")
    rows=[]
    for path in sorted(folder.glob("*.pt")):
        style,seed=path.stem.split("_")
        net=reader(style)
        net.cuda()
        state=torch.load(path,map_location="cpu",weights_only=True)
        for budget,s in state["states"].items():
            net.load_state_dict(s)
            p=study.read(net,x,style)[:,:16].reshape(*a.shape[:-1],16)
            for (axis,w,v),(j,i,y)in zip(windows(a),windows(p)):
                assert axis==j and w==i
                r=summarize(v,style,axis,w,y)
                rows.append(dict(seed=seed,budget=budget,**r))
        print(style,seed,flush=True)
        del net
    G.save(dest,rows)
