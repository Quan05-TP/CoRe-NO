"""Precompute a frozen exterior reconstruction on the exact H91 training stream.

Only unlabelled historical and current inputs are used for these features.
Cache small arrays of shape [pair, side, window, 16]. The target on the
query square stays in the separate H91 loss record.
"""
from pathlib import Path
import torch,time,numpy as np,sys
from . import source74 as a,sequence81 as b,source91 as twin,train111 as tr
from . import inputs83 as x,replay69,layout74 as l,adapt74 as old
from .registry import ar,save,table
from .design80 import rms,ctr
from reach53.budget import digest
ROOT="proxy116a"
CLOCK="fixed"
DIGEST=(
 "d696fbd4b667b871614939aef0c6adf2cdb39d3b7c5cd414d4d91e95dc0773a4",
 "906debcb1fb3e64f066f40a994493551cf13d072ffc198706fd328fced9bd24c",
 "908a92c8e1a2e83268b91d94097a978866bc1b64f6318afafa1c63862d6ae24a",
 "1edaee9258a489c12ac51ca64493a28b724f8bad5400d4a77f3e4fc7f9a02ed2",
 "9ed135859a74885af92438213577965f74af3f1c6f9b41fd37b80f06c72edbe6",
 "156e9161ae408165f7fec2b79adfd0e47e650c2a9ff375f89ffba60641b7ea2e",
 "e9cdf804369ab3f68e451907b484df08ccea03b425396d866a3525134575c4c7",
 "552ea9ca32c41da01d52f3718adc4493174724fe48c4881ab38a8340be5d55ce")


def anchor(home,i,device):
    rec=replay69.old.match68.verify(home,i,"SelfScale")
    assert rec["file"]==DIGEST[i] and rec["stats"]["used"][CLOCK][0]==32768
    return replay69.old_model(home,i,"SelfScale",CLOCK,device).eval()


def fields(net,p,g):
    _,_,s=x.extract(p,g)
    out=old.h53(net,p,g,0)
    v=ctr(out)/s[...,None]
    return v, s


def proxy(net,h,q,g,block=128):
    # All requested rows use their own scale from the H91 shared interface.
    out=[]
    for a,b in zip(h.split(block),q.split(block)):
        past=l.gather(a,g)[0][:,:,0]
        z=torch.cat((past,b),1)
        v,r=fields(net,z,g)
        out.append(v.float())
    return torch.cat(out)


def plan(i,r):
    for g in a.l.GAPS:
        for k in range(len(a.KINDS)):yield "bank",k,g
    for j in range(b.BLOCKS[r]):
        for g in a.l.GAPS:yield "series",j,g
    for j in range(twin.N[r]):yield "pair",j,(14,4)[j%2]


def original(home,i,r,src,k,g,device):
    get=lambda z,items:(torch.as_tensor(z[t],device=device) for t in items)
    if src=="bank":
        f=a.file(home,i,r,g,k)
        info=ar.get(f.with_suffix(".json"))
        assert info["seed"]==a.key(i,r,g,k)
        h,q=get(ar.load(f,info["sha"]),("h","q"))
        return h,q[:,0],info["sha"]
    if src=="series":
        f=b.path(home/b.SRC,i,r,k)
        info=b.verify(home/b.SRC,i,r,k)
        h,q=get(ar.load(f,info["sha"]),("h","q"))
        j=a.l.GAPS.index(g)
        return h[j],q[j],info["sha"]
    f,info=twin.verify(home,i,r,k)
    assert info["gap"]==g
    h,q=get(ar.load(f,info["sha"]),("h","q"))
    return h.flatten(0,1),q.repeat_interleave(2,0),info["sha"]


def compare(home,i,r,j,g,h,q,ref):
    assert ref["gap"]==g
    raw=ar.load(home/tr.CACHE/str(i)/f"{r}_{j}.npz",ref["sha"])["raw"]
    z=torch.as_tensor(raw,device=h.device)
    # Match all signed and context coordinates, and all normalized
    # historical readings, against the original feature tape.
    v,e,_,y,hist=tr.m.read(tr.m.pair(z)[0].flatten(0,1)[:,:tr.m.F])
    a,t=l.gather(h,g)
    packet=torch.cat((a[:,:,0],q[:,None]),1)
    w,d,s=x.extract(packet,g)
    label=x.limit(ctr(t),s[:,:20],2.)/s[:,:20,None]
    # Mean subtraction on float32-constant rows can produce roundoff
    # on CUDA. Verify raw digests, then mark the undefined exposure ratio
    # separately. Retain the source feature tape exactly as used previously.
    flat=packet.amax(-1)==packet.amin(-1)
    diff=(e[...,13]-d[...,13].float()).abs()
    count=int((flat&(diff>.00015)).sum())
    if ref["twin"]==0:
        org=ar.get(home/tr.base.CACHE/str(i)/(r+".json"))[j]
        assert org["sha"]==ref["source"]
        assert digest(h)==org["measurements"]and digest(q)==org["packet"]
        src=ar.load(home/tr.base.CACHE/str(i)/f"{r}_{j}.npz",org["sha"])["raw"]
        restored=torch.as_tensor(src,device=h.device)
        cached=tr.m.pair(z)[0].flatten(0,1)
        assert torch.equal(cached[:,:x.FEAT],restored[:,:x.FEAT])
        assert torch.equal(cached[:,tr.m.F:],restored[:,x.FEAT:])
    else:
        _,meta=twin.verify(home,i,r,j-(tr.SIZE[r]//1024-twin.N[r]))
        assert meta["sha"]==ref["source"]
    # The complete signed blocks are checked. Invariant summaries include
    # two small-denominator correlations. Report their differences against
    # a second backend separately; they are never recomputed for training.
    err_ctx=(e-d.float()).abs()/(1.+d.abs())
    assert err_ctx.isfinite().all()
    count_summary=int((err_ctx>.00015).sum())
    worst=0.
    for u,b0 in ((v,w),(hist,tr.m.full(h,g).unflatten(-1,(20,203))),(y,label)):
        err=float(((u-b0.float()).abs()/(1.+b0.abs())).max())
        assert err<.00015,(i,r,j,err)
        worst=max(worst,err)
    return worst,count,count_summary,float(err_ctx.max())


def record(home,i,r,j,ref,src,k,g,net,device):
    f=home/ROOT/str(i)/f"{r}_{j}.npz"
    d=f.with_suffix(".json")
    assert ref["twin"]==int(src=="pair")
    if d.exists():
        rec=ar.get(d)
        assert rec["stream"]==ref["sha"]and rec["net"]==DIGEST[i]and rec["clock"]==CLOCK
        assert ar.stamp(f)==rec["sha"]
        return rec
    tick=time.time()
    h,q,key=original(home,i,r,src,k,g,device)
    assert h.shape==(2048,4060)and q.shape==(2048,75)
    discrepancy,constant,issues,context=compare(home,i,r,j,g,h,q,ref)
    v=proxy(net,h,q[:,None],g).unflatten(0,(1024,2))
    assert v.shape==(1024,2,21,16) and v.isfinite().all()
    if src=="pair":
        torch.testing.assert_close(v[:,0,20],v[:,1,20],atol=3.e-5,rtol=.0001)
    sha=save(f,proxy=v.cpu().numpy())
    rec=dict(slot=i,role=r,group=j,source=src,number=k,gap=g,origin=key,
             stream=ref["sha"],net=DIGEST[i],clock=CLOCK,sha=sha,seconds=time.time()-tick,
             check=discrepancy,backend=device,constant=constant,issues=issues,context=context)
    ar.put(d,rec)
    return rec


@torch.no_grad()
def run(home,i,device,trial=False):
    torch.set_num_threads(1)
    if device=="cuda":
        assert torch.cuda.device_count()==1 and "A800"in torch.cuda.get_device_name()
        from reach53.budget import configure
        configure()
    start=time.time()
    dst=home/ROOT/str(i)
    dst.mkdir(parents=True,exist_ok=True)
    net=anchor(home,i,device)
    for r in ("choice","field"):
        data=ar.get(home/tr.CACHE/str(i)/f"{r}.json")
        work=list(plan(i,r))
        assert len(work)==len(data) and len(work)*1024==tr.SIZE[r]
        records=[]
        for j,(src,k,g)in enumerate(work):
            if trial and j not in (0,13,24,25,len(work)-1):continue
            row=record(home,i,r,j,data[j],src,k,g,net,device)
            records.append(row)
            if trial or j%8==0 or j==len(work)-1:
                print(r,i,j,src,g,round(time.time()-start,2),row["check"],flush=True)
        if trial:break
        assert len(records)==len(work) and all(z["check"]>=0. for z in records)
        ar.put(dst/(r+".json"),records)
    print("end",i,flush=True)


if __name__=="__main__":
    job,path,i,device,*args=sys.argv[1:]
    assert job==ROOT and args in ([],["trial"])
    run(Path(path),int(i),device,bool(args))
