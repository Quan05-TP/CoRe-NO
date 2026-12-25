"""Paired development runs for the boundary condition of the source."""
import torch
import numpy as np
from . import extended as E,learn,pilot as P,plates,development as X,check as K
from escape30 import stage,laws,curriculum
from inverse29.stage import joined
from . import pilot_transfer as U
from .convection import Cell


def control(folder):
    path=folder/"freedev31.npz"
    if path.exists():return
    cell=Cell(32,"cuda",319810,24,16)
    out=[]
    for j in range(12):
        out.append(cell.read(P.MODE,(112,227,418,672)[j%4],(5,16,29,34,8,22,40)[j%7]))
    t,m=map(torch.cat,zip(*out))
    wall,face=E.records(folder,"wallsdev31",("t","m"))
    assert torch.equal(face,m)
    assert not torch.allclose(t,wall)
    X.write(path,t=t,m=m)


def generate(folder):
    root=X.key(folder)
    control(folder)
    t,m=zip(*(E.records(folder,k+"dev31",("t","m"))for k in ("free","walls")))
    groups=torch.cat([a.long().repeat_interleave(4)+2*i for i,a in enumerate(m)])
    x,y=E.rows(torch.cat(t).flatten(0,1))
    X.write(root/"paired.npz",x=x,y=y)
    X.write(root/"pairedgrid.npz",g=groups)
    w,=E.records(folder,"wallsfit31")
    j=torch.arange(len(w),device=w.device)
    x,y=E.rows(w[j,j%4])
    X.write(root/"platefit.npz",x=x,y=y)
    lib=E.atlas.prepare(*X.read(folder,"memory"))
    spec=E.carrier.init(P.MODE,"cuda")
    bank=laws.make(P.MODE,"cuda",samples=(65536,32768),cheap=True)
    for name in ("platefit","paired"):
        x,=E.records(root,name,("x",))
        X.write(root/(name+"_physical.npz"),
              **{str(i):v for i,v in enumerate(laws.context(x,bank,batch=32))})
        X.write(root/(name+"_numeric.npz"),action=E.atlas.collect(x,lib))
        X.write(root/(name+"_carrier.npz"),carrier=E.carrier.collect(x,spec))
        print("new context",name,len(x),flush=True)


def train(folder,archive,mode,seeds=P.SEEDS,k="LiftNative"):
    # Swap equal numbers of examples in the same training slots.
    src=folder/"full"
    dest=folder/mode
    dest.mkdir(exist_ok=True)
    with curriculum.exact():
        data=P.fitting(archive,folder)
        optical=E.carrier.generate(P.MODE,4096,"cuda",3150101)
        rot,=E.records(folder,"cross31")
        box,=E.records(folder,"train3d31")
        wall,=E.records(folder,"wallslearn31")
        assert len(box)==len(wall),(len(box),len(wall))
        if mode=="mixed":
            box=box.clone()
            box[1::2]=wall[1::2]
        if mode=="plates":box=wall
        learn.diversify(data,optical,rot,box)
    for s in seeds:
        path=dest/f"{s}_{k}.pt"
        if path.exists():continue
        net,r,w=learn.fit(k,s,data,fixed=8192,batch=20,maximum=16384,
                          limit=22.,quantum=128)
        print("trained",s,k,mode,r["used"],flush=True)
        with path.with_suffix(".part").open("wb")as fp:
            torch.save((r,w["fixed"]),fp)
        path.with_suffix(".part").replace(path)
        del net,r,w


def add(a,b):
    return tuple(torch.cat((x,y))for x,y in zip(a[:2],b[:2]))+(joined([a[2],b[2]]),)


def data(folder):
    fit,cal,test,grid=E.data(folder)
    fit=add(fit,E.load(folder,"platefit"))
    test=add(test,E.load(folder,"paired"))
    k,=E.records(X.key(folder),"pairedgrid",("g",))
    grid[grid==15]+=torch.arange(384,device=k.device)%4
    return fit,cal,test,torch.cat([grid,k+19])


@torch.no_grad()
def probe(folder,dirs):
    with curriculum.exact():
        (x,y,h),_,(v,t,q),labels=data(folder)
        for mode in dirs:
            for seed in P.SEEDS:
                path=folder/mode/f"{seed}_LiftNative.pt"
                if not path.exists():continue
                net=P.restore(folder/mode,seed,"LiftNative")
                f=stage.fields(net,x)[2]
                g=stage.fields(net,v)[2]
                lib=U.fit(f,h,y,"Adaptive")
                p=U.run(g,q,lib)[0]
                for which,value in (("network",g[0]),("Adaptive",p)):
                    print("paired",mode,seed,which,K.summary(value,t,labels),
                          K.summary(value[labels>=15],t[labels>=15],labels[labels>=15].clamp_max(18).mul(0)+(labels[labels>=15]>=19).long()),flush=True)


def study(folder,archive):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    with curriculum.exact():
        generate(folder)
    probe(folder,("full",))
    for mode in ("mixed","plates"):
        train(folder,archive,mode)
        probe(folder,(mode,))
