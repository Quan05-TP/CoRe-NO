"""Secondary decomposition for the completed Frontier study, in risk units.

This does not retune, change predictions or redefine the decision. It
recomputes costs from full matched-action arrays, including every purchase.
"""
import sys
from pathlib import Path
import numpy as np
import torch
from . import archive as ar
from .frontier_score import DESIGN,POLICIES,CHOICES,CONTRAST,PRNG,PANELS,UNITS
from .horizon_reduce import CLOCKS,GAPS,configure,rows,SEAL as OLD_SEAL
from .horizon_stats import group,design,DRAWS
from .horizon_report import table,grouped,mean
from .evaluate import await_fit

SEAL="06b040759770f734d0856625225eb4a32454791d748348342dc05f28b6ee4cce"
METHODS=("Resolvent","FreeRay","NoSlope","Chord","PlainHead","SignedBranch","SelfScale",
         "DeepONet","AKR","TraceJ0","Zero")
ACTIONS=("Exchange","Even","Angular","Dense","Back","Long","Old","Uniform","Matched","Hindsight")
TAGS=("all","4","8","14")


def compare(raw,rate,acts):
    # raw [seed, gap, window, action, reader]. actions of the designated
    # policy are revealed one-hot. Selection of a single action is verified.
    n=len(raw)
    assert raw.ndim==5 and rate.shape==raw.shape[:4]and acts.shape==raw.shape[:3]+(len(POLICIES),)
    chosen=(raw*rate[...,None]).sum(3)
    per=rate.mean(2,keepdims=True)
    matched=(raw*per[...,None]).sum(3)
    uniform=raw.mean(3)
    hindsight=raw.min(3)
    all_loss=np.concatenate((chosen[:,:,:,None],raw,uniform[:,:,:,None],
                          matched[:,:,:,None],hindsight[:,:,:,None]),3)
    assert all_loss.shape[-2]==len(ACTIONS)
    assert ((rate==1)|(rate==0)).all()and (rate.sum(-1)==1).all()
    np.testing.assert_allclose(all_loss[...,0],acts[:,:,:,[POLICIES.index(k)for k in ACTIONS]],
                               rtol=2.e-12,atol=2.e-12)
    return all_loss


def sample(root,p,tick,keep):
    data=[]
    for i in range(8):
        home=root/"reduce54a"/tick/str(i)
        m=ar.get(home/"unit.json")
        assert m["seal"]==SEAL
        z=ar.load(home/(p+".npz"),m["cost"][p])
        proof=z["target"][:,0]
        groups=z["unit"]
        if i==0:
            y=proof
            units=groups
        assert (proof==y).all()and (groups==units).all()
        data.append((np.take(z["full"][keep,:,:,:,0],[DESIGN.readers.index(s)for s in METHODS],axis=3),
                     z["freq"][keep],z["policy"][keep,:,:,0]))
        del z
    r,u,v=map(np.stack,zip(*data))
    a=compare(r,u,v)
    assert np.array_equal(a[...,METHODS.index("Zero")][:,:,:,0],np.broadcast_to(y,a.shape[:3]))
    return a,u,y,units


def summarize(plan,p,a,r,y,ids,device="cuda"):
    # Bootstrap over units jointly across methods and policies, holding the
    # action sizes constant. Matched frequencies adapt to each resample.
    k=len(a)
    w=len(y)
    n=len(r[0])
    methods=a.shape[-1]
    const=a[:,:,:,1:7]
    den=np.bincount(ids,weights=y)
    def tensor(v):return torch.as_tensor(np.ascontiguousarray(v),device=device,dtype=torch.float64)
    def byunit(v):return tensor(group(v,ids).transpose(1,0,2,3,4)).flatten(1)
    rate=byunit(r[...,None])
    costs=byunit(const)
    plans=byunit(a[:,:,:,::len(ACTIONS)-1])
    z=[]
    for start in range(0,len(plan.seeds),512):
        sl=slice(start,start+512)
        basis=tensor(plan.panels[p][sl])
        wt=tensor(plan.seeds[sl])/k
        count=len(wt)
        def pooled(x,q):
            return (basis@x).reshape(count,k,n,-1,q)
        f=pooled(rate,1)
        f=f/f.sum(3,True)
        s=pooled(costs,methods)
        m=(f*s).sum(3,True)
        top=pooled(plans,methods)
        avg=torch.cat([top[:,:,:,:1],s,s.mean(3,True),m,top[:,:,:,1:]],3).mean(2)
        val=(avg*wt[:,:,None,None]).sum(1)/(basis@tensor(den))[:,None,None]
        z.append(val)
    out=torch.cat(z).cpu().numpy()
    ref=a.mean(1).sum(1)/y.sum()
    np.testing.assert_allclose(out[1:9],ref,rtol=4.e-12,atol=2.e-12)
    np.testing.assert_allclose(out[0],ref.mean(0),rtol=4.e-12,atol=2.e-12)
    return out


def effect(x):
    # All numbers use the same denominator in one sample.
    i={name:k for k,name in enumerate(ACTIONS)}
    value=lambda name:x[...,i[name],:]
    a,e,m,h=map(value,("Exchange","Even","Matched","Hindsight"))
    return dict(even=e,policy=a,matched=m,hindsight=h,
            matching=m-a,preference=e-m,net=e-a,opportunity=e-h,
            benefit_over_uniform=value("Uniform")-a,
            previous_chord=e[:,METHODS.index("Chord"),None]-e,
            previous_plain=e[:,METHODS.index("PlainHead"),None]-e,
            vs_no_edit=a[:,METHODS.index("FreeRay"),None]-a,
            vs_zero=1.-a)


def export(p,tick,tag,x):
    e=effect(x)
    np.testing.assert_allclose(e["matching"]+e["preference"],e["net"],atol=2.e-12)
    assert e["opportunity"].min()>-1.e-9
    for name,u in e.items():
        lo,hi=np.quantile(u[9:],[.025,.975],axis=0)
        for j,r in enumerate(METHODS):
            yield dict(tick=tick,subset=tag,panel=p,reader=r,metric=name,value=u[0,j],
                       lo=lo[j],hi=hi[j],positive=int((u[1:9,j]>0).sum()))


def run(root,out,slot):
    configure()
    assert slot in range(8)and torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
    assert ar.stamp(root/"fore54a"/"sealed.json")==SEAL
    tick=CLOCKS[slot//4]
    tag=TAGS[slot%4]
    keep=list(range(3))if tag=="all"else [GAPS.index(int(tag))]
    b=design(DRAWS,PRNG,count=8,sizes=dict(zip(PANELS,UNITS)))
    z=[]
    macro=0.
    for weight,p in zip(CONTRAST["Macro"],PANELS):
        x=summarize(b,p,*sample(root,p,tick,keep))
        z.extend(export(p,tick,tag,x))
        macro=macro+weight*x
        print(tick,p,tag,flush=True)
    z.extend(export("Macro",tick,tag,macro))
    f=out/f"stage{slot}.csv"
    rows(f,z)
    ar.put(f.with_suffix(".json"),dict(seal=SEAL,hash=ar.stamp(f)))
    print("end",slot,flush=True)


def summary(root,out):
    record=[]
    source=[]
    for i in range(8):
        await_fit(out/f"lane{i}.log",i,timeout=4500)
        label=f"stage{i}"
        rec=ar.get(out/(label+".json"))
        assert rec["seal"]==SEAL
        record.extend(table(out,label,rec["hash"]))
        for tick in CLOCKS:
            raw=root/"sim54a"
            info=ar.get(raw/f"{tick}{i}.json")
            assert info["slot"]==i and info["rows"]==589824
            source.extend(table(raw,tick+str(i),info["scores"]))
    bank=[]
    for label,part in grouped(source,("tick","gap","environment","reader")):
        assert len(part)==8
        keys=("initial","risk","full","unedited_full","target","empty","loses")
        if part[0]["stop"]:keys+=("gain","stop","forecast","slope")
        bank.append(dict(**label,**{k:None for k in ("gain","stop","forecast","slope")},
                         **mean(part,keys[:7])))
        bank[-1].update(mean(part,keys[7:]))
    rows(out/"values.csv",record)
    rows(out/"source.csv",bank)
    ar.put(out/"audit.json",dict(seal=SEAL,simulation=ar.stamp(out/"source.csv"),
               effects=ar.stamp(out/"values.csv"),draws=DRAWS,prng=PRNG))
    print("complete",len(record),len(bank),ar.stamp(out/"audit.json"),flush=True)


if __name__=="__main__":
    out,op,root=sys.argv[1:]
    if op=="collect":summary(Path(root),Path(out))
    else:run(Path(root),Path(out),int(op))
