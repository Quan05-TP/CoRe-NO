"""H177. Exploratory H170-only spectral audit after the published decision."""
from pathlib import Path
import torch,sys,h5py,numpy as np
from . import score173 as s,report150 as r,audit163 as v
from .registry import ar,table
from .report69 import archive
from .design80 import ctr
LOCK="b4107425e559a5fc3bbd69d6dc68305f99b9ad4097fc239e4dfe0cc98b5bae96"
D=s.D
p=s.p


def spectrum(x):
    c=torch.fft.fftfreq(128,d=1./128,device=x.device,dtype=x.dtype)
    i,j=torch.meshgrid(c,c,indexing="ij")
    z=torch.fft.fft2(x)
    d=z[:,1:]-z[:,:-1]
    k=torch.maximum(i.abs(),j.abs())
    r=i.square()+j.square()
    grad=2.-torch.cos(i*torch.pi/64.)-torch.cos(j*torch.pi/64.)
    records={}
    def ratio(a,b):return float(a.abs().square().sum().sqrt()/b.abs().square().sum().sqrt())
    def score(prefix,f):
        a=f[:,:10]
        g=(a[:,1:]*a[:,:-1].conj()).sum((0,1))/a[:,:-1].abs().square().sum((0,1)).clamp_min(1.e-15)
        test=f[:,-2:]
        power=(grad*test.abs().square()).sum((0,1))
        energy=(test.abs().square()).sum((0,1))
        records[prefix+"_rel"]=ratio(f[:,-2:]-g*f[:,-3:-1],test)
        records[prefix+"_time"]=ratio(f[:,-2:]-f[:,-3:-1],test)
        for b in (1,2,3,4,5,7,9,12,20):
            records[prefix+str(b)]=float(power[k<=b].sum()/power.sum())
    score("level",z)
    score("diff",d)
    yy=ctr((x[:,1:]-x[:,:-1])[:,-2:,62:66,62:66].flatten(2))
    for k0 in (2,3,4,5,6,8):
        # Diagnostic extrapolation in time of each Fourier coefficient with known room and time.
        t=torch.arange(11,dtype=x.dtype,device=x.device)/10.
        P=t[:,None]**torch.arange(k0,device=x.device)
        q=torch.arange(12,15,device=x.device,dtype=x.dtype)/10.
        B=(q[:,None]**torch.arange(k0,device=x.device))@torch.linalg.pinv(P)
        y0=ctr(((x[:,:11,62:66,62:66].flatten(2).transpose(-1,-2)@B.T).diff(dim=2)).transpose(-1,-2))
        records["ex"+str(k0)]=ratio(y0-yy,yy)
    records["std"]=float(x.std())
    records["change"]=float((x[:,1:]-x[:,:-1]).std())
    records["min"]=float(x.min())
    records["max"]=float(x.max())
    return records


@torch.no_grad()
def run(root,home,i):
    p.f.b.timecheck()
    doc,old,names=s.locked(home,LOCK)
    k=D.PARTS[i%4]
    g=D.GAPS[i//4]
    tags=[]
    if g==14:
        for n,reg in enumerate(D.data.REGIONS):
            with h5py.File(D.data.file(home,k,n),"r") as d:x=s.gpu(d["trajectory"][:,:,:,:,0]).double()
            z=spectrum(x)
            tags.append(dict(panel=k,regime=reg,**z))
            print(k,reg,*(round(z[a],5)for a in ("std","change","level3","diff3","diff5","diff9","diff12","diff_time","ex2","ex4","ex6")),flush=True)
        table(root/f"spec{i}.csv",tags)
    z=ctr(s.gpu(s.truth(home,k,g)))
    records=[]
    methods=("H168_Restore168","H168_Ungated","Frozen_H53","Legacy_H53","Kernel_LocalAxis","Kernel_Local",
             "Kernel_Long","Kernel_Smooth","Current_BlendTest117","Trans_Attention117","Calibrated_Relay145")
    vals=[]
    for j in range(8):
        ctrl=p.read(home,old,k,g,"time",j)
        file=p.f.out(home/p.STAGE,k,g,"time",j)
        fresh,_=s.checked(file,doc["predictions"][file.name])
        vals.append(s.gpu(np.concatenate([ctrl["pred"],fresh["pred"]],2)[:,:,[names.index(a)for a in methods]]))
    for reg,j in zip((*D.data.REGIONS,"all"),(slice(None,67),slice(67,134),slice(134,None),slice(None))):
        data=torch.cat([w[j]for w in vals])
        truth=z[j].repeat(8,1,1)
        a=v.excess(data,truth)
        for t,m in enumerate(methods):
            records.append(dict(panel=k,gap=g,regime=reg,method=m,**dict(zip(
                     ("loss","ratio","cos","signed","positive","global_loss","best_gain"),a[t].tolist()))))
    table(root/f"angles{i}.csv",records)
    print("end",i,flush=True)


def summary(root,home):
    for kind,n in (("angles",8),("spec",4)):
        rows=[v for j in range(n)for v in r.read(root/f"{kind}{j}.csv")]
        table(root/f"{kind}.csv",rows)
    archive(home,root,["spec.csv","angles.csv"],"pack177_")


if __name__=="__main__":
    folder,path,i=sys.argv[1:]
    if i=="summary":summary(Path(folder),Path(path))
    else:run(Path(folder),Path(path),int(i))
