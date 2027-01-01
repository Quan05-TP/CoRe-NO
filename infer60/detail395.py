"""Check the time localization, predictability and channel patterns of development residuals."""
import sys,numpy as np
from pathlib import Path
from . import value394 as h,array387 as v,acquire386 as a,paths389 as b
from .registry import ar,table
from .report69 import archive
ROOT="detail395a"
def run(root,home,i):
    j=i//4
    d=v.measured(home,j)
    rows=[];stats=[]
    for k in range(i%4,12,4):
        obj=a.DEV[k//2];kind=a.MASKS[k%2]
        tr,te=a.mask(d.n,kind)
        z=v.preprocess(d.observed(obj,kind))
        Z=v.preprocess(d.development(obj))
        assert np.max(abs(z-Z[:,tr]))<1.e-8
        X,phi=h.shifted(d,z,tr)
        da=b.timepath(d,z,kind,(None,)*5)
        mask,q,raw,c=h.scaled(d,z,kind)
        av=X.mean(1,keepdims=True)/phi[te]
        B=av.copy();B[:,mask]=q
        zz=[B,da["Traces"],av,da["Near"],v.linear(d.angle,tr,te)@z]
        yt=v.invert(Z*phi,False)
        PP=np.stack([v.invert(q*phi[te],False) for q in zz])
        total=(yt[:,te]**2).sum()
        mid=round(d.radius.mean()*a.FS/d.c-v.SAMPLES[0])
        grid=[0,mid-521,mid-278,mid-100,mid+100,mid+278,mid+520,v.Q]
        for n,(l,r) in enumerate(zip(grid,grid[1:])):
            x=yt[:,:,l:r]
            den=(x[:,te]**2).sum()
            power=(x*x).sum((0,2))
            corr=np.fft.fft(x,axis=1)
            peak=(abs(corr)**2).mean((0,2))[:d.n//2+1]
            center=x.mean(1,keepdims=True)
            yy=x-center
            def auto(z,m):
                u=z[:,:-m];v0=z[:,m:]
                return (u*v0).sum()/np.sqrt((u*u).sum()*(v0*v0).sum())
            row=dict(device=j,layout=kind,subject=obj,n=n,energy=den/total,avpow=power[te].sum()/power[tr].sum(),
                energycv=power.std()/power.mean(),dc=peak[0]/peak.sum(),order=int(peak[1:].argmax()+1),maxm=peak[1:].max()/peak.sum(),
                **{"c"+str(m):auto(yy,m)for m in (1,2,3,4,8,16,32,64)})
            for name,bb in zip(("shift","local","mean","near","linear"),PP):
                est=bb[:,:,l:r]
                row[name]=np.sqrt(((est-x[:,te])**2).sum()/den)
            rows.append(row)
            if kind=="sparse":
                for pos,p in enumerate(power):
                    stats.append(dict(device=j,subject=obj,n=n,pos=pos,ratio=p/power.mean()))
    ar.put(root/f"r{i}.json",dict(rows=rows,stats=stats))
    print("end",i,flush=True)
def summary(root,home):
    rows=[r for i in range(8)for r in ar.get(root/f"r{i}.json")["rows"]]
    stats=[r for i in range(8)for r in ar.get(root/f"r{i}.json")["stats"]]
    tab=[]
    for j in range(2):
        for kind in a.MASKS:
            for n in range(7):
                sub=[r for r in rows if r["device"]==j and r["layout"]==kind and r["n"]==n]
                assert len(sub)==6
                d={key:np.mean([v[key]for v in sub])for key in sub[0]if key not in ("device","layout","subject","n")}
                tab.append(dict(device=j,layout=kind,n=n,**d))
                print(j,kind,n,*[round(d[k],3)for k in ("energy","avpow","c1","c2","dc","shift","local","mean","near","linear")])
    by=[]
    for j in range(2):
        for n in range(7):
            sub=[r for r in stats if r["device"]==j and r["n"]==n]
            q=np.array([r["ratio"] for r in sub]).reshape(6,a.N[j])
            for pos,g in enumerate(q.mean(0)):by.append(dict(device=j,n=n,pos=pos,ratio=g,dev=q.std(0)[pos]))
            z=q.mean(0)
            if n in (1,3,5):print(j,n,"ends",z.argsort()[:6],z.argsort()[-6:],z.min(),z.max())
    table(root/"objects.csv",rows)
    table(root/"summary.csv",tab)
    table(root/"channel.csv",by)
    files=["objects.csv","summary.csv","channel.csv"]
    ar.put(root/"sealed.json",dict(files={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack395_")
if __name__=="__main__":
    root,home,job=Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3]
    assert root.name==ROOT
    if job=="summary":summary(root,home)
    else:run(root,home,int(job))
