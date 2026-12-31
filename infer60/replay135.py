"""Does the frozen public model distinguish earlier controlled alternatives?

All simulations have been opened in H106. This exploratory replay cannot
modify, select or replace a public predictor. The public reserve is unused.
"""
from pathlib import Path
import time,sys,numpy as np,torch
from . import read132 as m,reduce108 as r,pairs108 as a,reduce133 as q
from .registry import ar,save,table
from .report69 import archive
from reach53.budget import configure
src="6d37dc114e4a2026d85987ecd91835cb1fcc012f2bd4ceeb4bce6f9fd7f7a3b1"
policy="93b965d3d2558ca5ea9d1708b101fde498b5f55bcb9fd7af63817f44c130719a"
read="731cdea77baec35382445f01d32deb46277ae55145c06ff30a5ca01cf2de20f9"
d=m.d
T="time"
MORE=("H106_Observable","H106_NoState","H106_NoTransfer","Ref_AKR","Ref_H53","Ref_Trace","Zero")
NAMES=m.NAMES+MORE
SELECT=(m.MAIN,*q.MECHANISM,"Change_LawPacket","Change_LawInitial","Change_LawFlip",
        "Change_LawFrozen","Change_LawFixed","Q130_OmitBoth","Change_BlendTest117",
        "Full_Current117","Full_BlendTest117","Frozen_H53",*MORE[:-1])


def plans(home):
    return [("pairs",*v)for v in d.studies(home,"pairs")]


def filename(root,tag,i):return root/f"{tag}_{i}.npz"


def record(root,tag,i):
    p=filename(root,tag,i)
    note=ar.get(p.with_suffix(".json"))
    assert (note["src"],note["tag"],note["i"],note["policy"])==(src,tag,i,policy)
    assert tuple(note["methods"])==NAMES
    return ar.load(p,note["sha"])


def prior(home,doc,row):
    def read(role):
        return m.c.as_torch(r.s.load(home,doc,row,role),"cpu")
    lin,aux,ext=map(read,("linear","common","exterior"))
    views={}
    for role in ("free","frozen","base"):
        s=read(role)
        views[role]=m.support.license(s["z"],s["v"],s["length"],aux["unit"][:,20:],row[2])
    return lin,aux,ext,views


@torch.no_grad()
def run(root,home,i):
    configure()
    torch.set_num_threads(1)
    assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    doc=r.s.get(home,src)
    key=m.keys(home)
    assert key[118]==read
    anchor=m.features.anchor.anchor(home,i,"cuda")
    nets=m.banks(home,i,T,key,"cuda")
    weights=m.load(home,policy,i,T)
    start=time.time()
    for row in plans(home):
        _,tag,g,n,t,sha=row
        f=filename(root,tag,i)
        if f.with_suffix(".json").exists():
            record(root,tag,i)
            continue
        h,w=d.read(home,m.c.LOCK,row,"cuda")
        u,s,ref=m.prepare(anchor,h,w,g)
        neural=m.forecast(nets,u,s).cpu()
        ref=ref.cpu()
        state=prior(home,doc,row)
        op=m.evidence(state,ref,g)
        field,detail=m.adapt(weights,op,neural,ref)
        field+=state[0]["level"][...,m.c.LEVEL,None,None]
        old=r.s.load(home,doc,row,"old",i,T)["pred"]
        last=r.s.load(home,doc,row,"last",i,T)["pred"]
        extra=np.concatenate((last[:,:, [r.s.last.NAMES.index(k)for k in MORE[:3]]],
                          old[:,:,[m.c.c.NAMES.index(k)for k in MORE[3:6]]],
                          np.zeros((n,t,1,16))),2)
        allpred=np.concatenate((field.numpy(),extra),2)
        assert allpred.shape==(256,1,len(NAMES),16)
        # First access to an earlier synthetic target follows prediction.
        meta,y,idx=r.verify(home,row)
        pair=allpred[idx,0].reshape(128,2,len(NAMES),16)
        num,den=r.pairnum(pair,y)
        peak=np.max(np.abs(pair[:,0]-pair[:,1]),(0,2))
        silent=(meta["arm"]=="Unseen")
        if silent:
            # Never credit floating point differences for identical inputs.
            common=.5*(pair[:,0]+pair[:,1])
            mean=np.stack([common,common],1)
            shadow,_=r.pairnum(mean,y)
            assert not shadow[:,2].any()
        else:shadow=num
        digest=save(f,num=num,den=den,peak=peak,common=shadow)
        ar.put(f.with_suffix(".json"),dict(tag=tag,src=src,i=i,policy=policy,methods=NAMES,sha=digest))
        print("ready",i,tag,round(time.time()-start,2),flush=True)
    print("end",i,flush=True)


def points(root,tag,home):
    values=[record(root,tag,i)for i in range(8)]
    num,common=(np.stack([z[k]for z in values],1)for k in ("num","common"))
    den=values[0]["den"]
    peak=np.max([v["peak"]for v in values],0)
    for d0 in values:np.testing.assert_array_equal(d0["den"],den)
    original=r.item(home/r.RED,tag,src)
    j=d.CLOCKS.index(T)
    np.testing.assert_array_equal(den,original["den"])
    index=r.s.names(home)
    for k in MORE:
        np.testing.assert_array_equal(num[...,NAMES.index(k)],original["num"][:,:,j,:,index.index(k)])
    return num,common,den,peak


def samples(num,den,slots,group):
    # Shapes 128 * 8 * 6 * 91 and 128 * 6. Report equal law means.
    ids=[NAMES.index(k)for k in SELECT]
    mat=num[:,:,0,ids].reshape(128*8,-1)
    value=[]
    floor=[]
    for i in range(0,len(slots),256):
        b=group[i:i+256]
        s=slots[i:i+256]
        ix=(b[:,:,None]*s[:,None]).reshape(len(b),-1)
        value.append((ix@mat)/((b@den[:,0])*s.sum(1))[:,None])
        floor.append((b@den[:,3])/(b@den[:,0]))
    score=np.vstack(value)
    base=score[:,0]
    return {"error":base,"current_bound":np.concatenate(floor),
            "exceeds_current":np.concatenate(floor)-base,
            **{k:score[:,j]-base for j,k in enumerate(SELECT[1:],1)}}


def summary(home,root):
    slots=a.e.counts(np.random.default_rng(1340134),10000,8)
    allrows=[]
    stats=[]
    for g in d.GAPS:
        for case in d.SCENARIO:
            merged={}
            for law in d.PAIRED:
                tag=f"{law}_{case}_{g}"
                num,common,den,peak=points(root,tag,home)
                score=r.div(num.sum(0).mean(0),den.sum(0)[:,None])
                shadow=r.div(common.sum(0).mean(0),den.sum(0)[:,None])
                lower=den[:,3].sum()/den[:,0].sum()
                if case=="Unseen":assert (shadow[0]>=lower-1.e-9).all()
                for j,method in enumerate(NAMES):
                    allrows.append(dict(gap=g,case=case,law=law,method=method,bound=lower,
                         **dict(zip(r.TRAITS,score[:,j])),peak=peak[j],common_error=shadow[0,j]))
                x=samples(common,den,slots,a.draw(10000,law,g))
                for name,v in x.items():
                    merged.setdefault(name,[]).append(v)
                    stats.append(dict(gap=g,case=case,law=law,quantity=name,**a.e.bounds(v)))
            for name,seq in merged.items():
                v=np.mean(seq,0)
                stats.append(dict(gap=g,case=case,law="Mean",quantity=name,**a.e.bounds(v)))
                if name in ("error","exceeds_current","Q130_OmitLaw","Q130_OmitRead","H106_Observable"):
                    print(g,case,name,*(round(stats[-1][k],5)for k in ("point","lo","hi")),flush=True)
    table(root/"replay.csv",allrows)
    table(root/"intervals.csv",stats)
    ar.put(root/"protocol.json",dict(synthetic=src,read=read,policy=policy,clock=T,
              names=NAMES,contrasts=SELECT,draws=10000))
    archive(home,root,["replay.csv","intervals.csv","protocol.json"],"pack135_")


if __name__=="__main__":
    root,path,index=sys.argv[1:]
    if index=="summary":summary(Path(path),Path(root))
    else:run(Path(root),Path(path),int(index))
