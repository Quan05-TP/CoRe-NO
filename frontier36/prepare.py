"""GPU data preparation in the shared workspace.

Every worker claims its own file group before computing it. A finished
group is reused only after checking its complete byte hashes. Real
test queries are absent. The eight GPUs can enter in any order.
"""
from pathlib import Path
from hashlib import sha256
import json,time,os
import torch
import numpy as np
from relay35 import acoustic,cells,regimes,source
from relay34 import material,packets
from reach33 import widths
from aperture32 import sources,shot,sound
from . import pressure,shear,parallel,exchange


def filehash(path):
    h=sha256()
    with path.open("rb")as f:
        for b in iter(lambda:f.read(2**20),b""):h.update(b)
    return h.hexdigest()


def receipt(path,doc):
    q=path.with_suffix(".tmp"+str(os.getpid()))
    q.write_text(json.dumps(doc,sort_keys=True,allow_nan=False,indent=1)+"\n")
    os.replace(q,path)


def paths(root):
    return tuple(root/("b"+str(i))for i in (35,34,33,32))


def pressure_bank(folder,number,split="Study",batch=128,limit=None,skip=0):
    # Same seeds and cloud in the two resolutions tested locally.
    import time
    assert split in ("Study","Cal")
    label=("Layer","Gauss")[number]
    offset=int(split=="Cal")
    seed=34000013+offset*20000+number*5000
    sizes=((100,120,128,140,128,128,120,128),(128,120,100,140,128,128,128,120))[offset]
    dest=folder/(label+split+".npz")
    batches=limit or (1024,48)[offset]
    start=time.monotonic()
    x=[]
    with material.curriculum.exact():
        for j in range(skip,skip+batches):
            u=material.iid(number==0,sizes[j%8],seed+j,batch,"cuda",j==skip,(j//8+j)%8)
            assert torch.isfinite(u).all() and u.abs().max()<15.
            x.append(u.cpu().numpy())
            if j%64==63 or j in (0,7):
                print(label,split,j+1,batches,round(time.monotonic()-start,2),flush=True)
    material.save(dest,np.concatenate(x),side=sizes,seed=seed,batch=batch,batches=batches)


def tasks(root,tiny=False):
    d,c,b,a=paths(root)
    for v in paths(root):v.mkdir(exist_ok=True,parents=True)
    def slot(folder,names,suffix,fn,*args,**kw):
        files=[folder/(s+suffix+".npz")for s in names.split()]
        return files,lambda:fn(*args,**kw)
    def archive(folder,name,fn,seed,*args,**kw):
        path=folder/(name+".npz")
        return [path],lambda:fn(path,seed,*args,**kw)
    def lower(n):
        return 1 if tiny else n
    x={}
    for j,k in enumerate(("Layer","Gauss")):
        x["field"+k]=slot(c,k,"Study",pressure_bank,c,j,limit=lower(1024))
        x["wide"+k]=archive(b,k+"Study",sound.simulate,3310001+2000*j,j==0,lower(512),
                              sides=(80,100,120,140))
    x["width"]=archive(b,"WidthStudy",widths.make,3317127,lower(24))
    x["cross"]=slot(d,"Cross","Study",cells.integrate,d,"Study",batches=lower(32))
    x["shot"]=archive(b,"ShotStudy",shot.simulate,3316049,lower(256))
    x["flow"]=archive(a,"flowStudy",sources.convection,3217513,lower(24))
    for suffix in ("Study","Cal"):
        x["packet"+suffix]=slot(c,"path eddy periodic",suffix,packets.make,c,suffix,n=64 if tiny else None)
        x["room"+suffix]=slot(d,"Room",suffix,acoustic.make,d,suffix,batches=6 if tiny else None)
        x["interface"+suffix]=slot(d,"Layered",suffix,exchange.generate,d,suffix,batches=6 if tiny else None)
        x["shear"+suffix]=slot(d,"Shear",suffix,shear.generate,d,suffix,batches=6 if tiny else None)
        x["extra"+suffix]=slot(d,"Pulse Plume",suffix,regimes.generate,d,suffix,batches=6 if tiny else None)
    for j,k in enumerate(("Layer","Gauss")):
        x["fresh"+k]=slot(c,k,"Cal",pressure_bank,c,j,"Cal",limit=lower(48))
        x["old"+k]=archive(a,k+"Cal",sound.simulate,3226513+200*j,j==0,lower(24))
    x["calflow"]=archive(a,"flowCal",sources.convection,3217939,lower(8))
    x["calshot"]=archive(a,"ShotCal",shot.simulate,3229325,lower(16))
    x["calcross"]=slot(d,"Cross","Cal",cells.integrate,d,"Cal",batches=lower(4))
    assert len({f for a,_ in x.values()for f in a})==sum(len(a)for a,_ in x.values())
    return x if tiny else parallel.schedule(root,x)


def marks(root,items):
    return {v.relative_to(root).as_posix():filehash(v)for v in items}


def group(root,slot,k,entry,code):
    files,run=entry
    path=root/(k+".json")
    if path.is_file():return
    t=time.time()
    print("build",slot,k,t,flush=True)
    # Do not mix stale outputs from another code digest with this run.
    assert not any(p.is_file()for p in files),("uncommitted",k)
    run()
    torch.cuda.synchronize()
    pressure.CACHE.clear()
    torch.cuda.empty_cache()
    for p in files:
        with np.load(p,allow_pickle=False)as z:
            x=z["values"]
            assert x.dtype==np.float32 and np.isfinite(x).all()
            print("built",slot,k,p.name,x.shape,round(time.time()-t,3),flush=True)
            del x
    rec=dict(files=marks(root,files),code=code,slot=slot,start=t,elapsed=time.time()-t)
    receipt(path,rec)


def check(root,code,items=None):
    jobs=tasks(root) if items is None else items
    allfiles={}
    for k,(files,_)in jobs.items():
        v=json.loads((root/(k+".json")).read_bytes())
        assert v["code"]==code and v["files"]==marks(root,files)
        allfiles.update(v["files"])
    return sha256(json.dumps(allfiles,sort_keys=True).encode()).hexdigest()


def prepare(root,slot,code,tiny=False):
    import fcntl
    torch.set_num_threads(1)
    start=time.monotonic()
    jobs=tasks(root,tiny)
    assert len(jobs)==(25 if tiny else 61)
    while True:
        pending=0
        for k,entry in jobs.items():
            if (root/(k+".json")).is_file():continue
            if not tiny and parallel.depends(root,k):
                pending+=1
                continue
            with (root/(k+".lock")).open("a") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    pending+=1
                else:
                    group(root,slot,k,entry,code)
        if not pending:break
        if time.monotonic()-start>7200:raise TimeoutError("source preparation")
        time.sleep(3)
    digest=check(root,code,jobs)
    print("banked",slot,digest,round(time.monotonic()-start,2),flush=True)
    return digest


def validation(root,n=384):
    folders=paths(root)
    rows=list(source.synthetic(*folders,"Cal"))+list(regimes.tests(folders[0],"Cal"))
    rows.extend(shear.tests(folders[0],"Cal"))
    rows.extend(exchange.tests(folders[0],"Cal"))
    j,idx,x,y,g=source.select(rows,n)
    assert len(set(j))==len(j)==56
    assert x.shape==(56*n,75) and y.shape==(56*n,160)
    assert np.isfinite(x).all()and np.isfinite(y).all()
    return j,idx,x,y,g
