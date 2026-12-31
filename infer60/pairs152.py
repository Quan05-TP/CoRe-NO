"""Replay frozen deployment on counterfactual pairs from H106.
This diagnostic supplies no predictions for H149 validation or selection.
"""
from pathlib import Path
import time,sys,numpy as np,torch
from . import fore149 as f, replay135 as old,reduce108 as r,pairs108 as a
from .registry import ar,save,table
from .report69 import archive

d=old.d
T="time"
src=old.src
NAMES=f.COLUMNS+(f.H,"Legacy_AKR","Legacy_Trace")
SELECT=(f.MAIN,f.RAW,f.BASE,f.H,"Legacy_Trace","Legacy_AKR",*f.MECHANISM,*f.MATCH)
STAGE="pairs152a"
plans=old.plans
filename=old.filename


def record(root,tag,i):
    p=filename(root,tag,i)
    note=ar.get(p.with_suffix(".json"))
    assert (note["src"],note["tag"],note["i"],note["policy"])==(src,tag,i,policy)
    assert tuple(note["methods"])==NAMES
    return ar.load(p,note["sha"])


def maps(home,row,doc,device):
    stored=r.s.load(home,doc,row,"linear")
    x=torch.as_tensor(stored["legacy"],device=device)
    return x


@torch.no_grad()
def run(root,home,i):
    start=f.b.timecheck()
    assert f.clocks(home)==policy
    doc=r.s.get(home,src)
    anchor=f.b.frozen.p.anchor(home,i,"cuda")
    bank=f.read.selected(home,i,T,policy)
    for row in plans(home):
        _,tag,g,n,t,sha=row
        path=filename(root,tag,i)
        if path.with_suffix(".json").exists():
            record(root,tag,i)
            continue
        h,q=d.read(home,old.m.c.LOCK,row,"cuda")
        u,s,y=f.t.prepare(h,q,g,anchor)
        prior=f.b.valid_h53(anchor,h,q,g)
        basis=f.ctr(f.b.kr.packet(h,q,g)[0].double())
        nested=f.t.strict_bank(h,g)
        legacy=maps(home,row,doc,"cuda")
        neural=f.single(u,s,*bank)
        z,aux=f.score_maps(h,q,g,prior,legacy,basis,neural,nested)
        extra=legacy[:,20:,[f.b.c.BASIC.index(k)for k in ("AKR","Trace")]]
        allpred=torch.cat((z,prior[:,20:,None],extra.double()),2).cpu().numpy()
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
        digest=save(path,num=num,den=den,peak=peak,common=shadow)
        ar.put(path.with_suffix(".json"),dict(tag=tag,src=src,i=i,policy=policy,methods=NAMES,sha=digest))
        print("ready",i,tag,round(f.b.clock("cuda")-start,2),flush=True)
    print("end",i,flush=True)


def points(root,tag,home):
    values=[record(root,tag,i)for i in range(8)]
    num,common=(np.stack([z[k]for z in values],1)for k in ("num","common"))
    den=values[0]["den"]
    peak=np.max([v["peak"]for v in values],0)
    for d0 in values:np.testing.assert_array_equal(d0["den"],den)
    return num,common,den,peak


def samples(num,den,slots,group):
    # Paired trials by slots, statistics and methods. Report equal law means.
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
                if name in ("error","exceeds_current","Trans_NoTime145","Trans_NoPath145",f.BASE,f.RAW):
                    print(g,case,name,*(round(stats[-1][k],5)for k in ("point","lo","hi")),flush=True)
    table(root/"replay.csv",allrows)
    table(root/"intervals.csv",stats)
    ar.put(root/"protocol.json",dict(synthetic=src,read=policy,policy=policy,clock=T,
              names=NAMES,contrasts=SELECT,draws=10000))
    archive(home,root,["replay.csv","intervals.csv","protocol.json"],"pack152_")


if __name__=="__main__":
    root,path,index,policy=sys.argv[1:]
    assert root==STAGE and f.clocks(Path(path))==policy
    if index=="summary":summary(Path(path),Path(root))
    else:run(Path(root),Path(path),int(index))
