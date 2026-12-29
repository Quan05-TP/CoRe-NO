"""End-to-end dry run with artificial identifiers and answers on the cluster."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from reach53.budget import configure
from .registry import (SLOTS,ACQ,PRED,READERS,N,MAIN,CHOICES,ar,valid,snapshot,ORD,
    NEURAL,LINEAR,SOLVER,CTRL,PRIMARY,OBS,sealed,RED,STEMS,thefile,gaps)
from . import orders,forecast,reduce,decision
from .inference import draw,load,counts
from .test_inference import run as inference


def failure(fn):
    try:fn()
    except (ValueError,RuntimeError,AssertionError):return
    raise AssertionError("accepted corrupt artifact")


def rehearsal(home,p,rng):
    k=128 if p in STEMS else 16
    g=len(gaps(p))
    n=k*(54 if g==3 else 300)
    a=np.zeros((g,n,27),"f")
    a[:,:,0]=np.arange(n)
    extra=np.zeros((g,n,N,48),"f")
    extra[:,:,:,0]=np.arange(N)
    truth=rng.normal(size=(n,16)).astype("f")
    act=rng.integers(0,N,size=(g,n,len(CHOICES)),dtype="u1")
    act[:,:,len(decision.METHODS):len(decision.METHODS)+N]=np.arange(N)
    scale=np.repeat(np.arange(k),n//k)
    md=dict(windows=n,groups=k,
        pilot=ar.pack(thefile(home/"pilot60a",p),x=a),
        extra=ar.pack(thefile(home/"extra60a",p),x=extra),
        answer=ar.pack(thefile(home/"answer60a",p),y=truth,era=scale,pitch=scale,cluster=scale))
    sim={s:md for s in reduce.PANELS}
    dest=home/OBS/"manifest.json"
    ar.put(dest,dict(eligible=True,overlap=dict(repeated_sequence=0),panels=sim))
    key=ar.stamp(dest)
    ar.put(home/OBS/"audit.json",dict(key=key,flags=[]))
    valid(home,key)
    failure(lambda:valid(home,"0"*64))
    v=forecast.packets(home,p,sim)
    # The row and action sentinels must match after every reshape.
    rows=np.arange(n)[None,:,None]
    assert np.array_equal(v[:,:,:,0],np.broadcast_to(rows,(g,n,N)))
    assert (v[:,:,:,27]==np.arange(N)).all()
    assert (v[:,:,:,75]%N==np.arange(N)).all()
    assert (v[:,:,:,75]//N==np.asarray([reduce.gaps("ks").index(i) for i in gaps(p)])[:,None,None]).all()
    idx=ar.pack(thefile(home/ORD/"time"/"0",p),choice=act)
    lock=dict(readers=list(READERS),choices=list(CHOICES),split=key,schedule={"time0":{"files":{p:idx}}})
    where=home/ORD/"locked.json"
    ar.put(where,lock)
    lid=ar.stamp(where)
    snapshot(home,lid)
    schedule={}
    # One physical payload shared by diagnostic hard links.
    base=truth[None,:,None,:]+rng.normal(size=(g,n,N,16))*.5
    out=base.astype("f")
    same=home/"same.npz"
    sha=forecast.save(same,pred=out,native=out)
    for name in READERS:
        d=thefile(forecast.folder(home,0,"time",name),p)
        z="ref" if name in LINEAR else "0/time"
        if name==PRIMARY:
            h=forecast.save(d,pred=out,diagnostics=rng.uniform(size=(g,n,N,len(forecast.FIELD))).astype("f"))
        elif name=="Zero":h=forecast.save(d,pred=out*0.,native=out*0.)
        else:
            d.parent.mkdir(parents=True,exist_ok=True)
            d.hardlink_to(same)
            h=sha
        schedule[f"{z}/{name}/{p}"]=h
    file=home/PRED/"sealed.json"
    ar.put(file,dict(split=key,lock=lid,inventory=schedule))
    sid=ar.stamp(file)
    rec,book=sealed(home,sid)
    failure(lambda:sealed(home,lid))
    data,cal,bins=reduce.reduce(home,rec,book,p,0,"time",dev="cpu")
    assert len(cal)==g and bins
    j=np.arange(g)[:,None]
    err=(out.astype("d")[j,np.arange(n)[None],act[:,:,0]]-truth)
    r=np.sqrt(((err-err.mean(-1,keepdims=True))**2).mean(-1))
    np.testing.assert_allclose(r,data["policy"][:,:,0,0],rtol=1.e-11)
    altered=thefile(home/ORD/"time"/"0",p)
    with altered.open("ab")as f:f.write(b"tampered")
    failure(lambda:orders.decision(home,book,"time",0,p))
    with same.open("ab")as f:f.write(b"tampered")
    failure(lambda:forecast.get(home,rec,0,"time","Gradient",p))
    print("paired dry score and tamper check",p,n,flush=True)


def run():
    configure()
    inference()
    for p in ("ks","Maxwell"):
        with tempfile.TemporaryDirectory(prefix="infer60_test_")as d:
            rehearsal(Path(d),p,np.random.default_rng(873008))


if __name__=="__main__":run()
