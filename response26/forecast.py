"""Exactly one exterior history in, prediction and scores out."""
from pathlib import Path
import gc, os, sys, traceback, time, json
import numpy as np
import torch
from continuum25 import dispatch as D
from . import execute as U, exterior as X


def stamp(device):
    U.M.sync(device)
    return time.perf_counter()

P, H, I, T, C = U.P, U.H, U.I, U.T, D.C
Q = P.Q


def data(home,mode,public,paired,device):
    x,y,signature=Q.E.cal(home,mode)
    a=Q.joint(home,mode,public,paired)
    assert x.shape==(3*Q.E.NTRAIN,75) and a.shape==(Q.TOTAL,75)
    z=torch.as_tensor(a,device=device)
    c=torch.as_tensor(x,device=device)
    target=C.core(torch.as_tensor(y,device=device))
    return (z,C.diagnose(z,mode),I.tag(a)),(c,C.diagnose(c,mode),target,signature)


def order():
    # Physical and intervention labels never enter this inverse shuffle.
    r=np.argsort(Q.order())
    v=np.r_[r[:Q.PUBLIC][X.RESTORE],r[Q.PUBLIC:]]
    assert np.array_equal(np.sort(v),np.arange(Q.TOTAL))
    return v


def verify(fields,arm,size=Q.TOTAL):
    shapes=dict(deep=(size,16),factor=(size,),strip=(min(size,Q.PUBLIC),160))
    if arm in P.ADDED:
        shapes.update(logits=(size,9),base=(size,16),update=(size,16))
    if arm==P.NOMINEE:
        shapes.update(features=(size,54),law=(min(size,Q.PUBLIC),547),baseline=(min(size,Q.PUBLIC),160))
    assert set(shapes)==set(fields)
    for k,shape in shapes.items():
        assert fields[k].shape==shape and np.isfinite(fields[k]).all(),(k,fields[k].shape)
    assert np.array_equal(fields["strip"][:,I.CORE],fields["deep"][:min(size,Q.PUBLIC)])
    assert (fields["factor"]>=0).all() and (fields["factor"]<=1.5).all()
    if arm in P.ADDED:
        np.testing.assert_allclose(fields["update"]+fields["base"],fields["deep"],
                                   atol=1.e-6,rtol=1.e-5)
    if arm==P.NOMINEE:
        assert np.array_equal(fields["baseline"][:,I.CORE],fields["base"][:min(size,Q.PUBLIC)])
        assert np.array_equal(fields["features"][:,0],fields["factor"])
        assert np.all((fields["features"][:,2:]>=0)&(fields["features"][:,2:]<=1))


def probability_raw(info,p,q,y,law,chance):
    # Same transfer features, two *different* binary events for the
    # deployed raw and common postprocessed actions. All fits in source.
    v,b,tags=info
    models=[]
    for k in (0,1):
        inside=tags==bool(k)
        u=p[inside].double()
        z=q[inside]
        _,features,*_=C.adjust(u,z,(v[inside],b[inside]),law[k][0])
        ok=C.skill_event(u,y[inside].double())
        plus=torch.cat((features,chance[inside]),1)
        models.append((C.logistic(features,ok),ok.mean(0),C.logistic(plus,ok)))
    # A single sibling predicts the sign event without consulting the
    # other three. A full set exists only for the calibration sample.
    def delta(t):
        a,b,c,d=t.double().reshape(-1,4,16).unbind(1)
        return torch.stack([b+d-a-c,a+b-c-d,b+c-a-d],1)*.25
    d=delta(y)
    good=((delta(p)-d).square().mean(-1)<d.square().mean(-1)).double()
    s=q[:,6:9].double()
    ok=good.repeat_interleave(4,0)
    assert len(ok)==len(s)
    return models,C.logistic(s,ok),good.mean(0)


def probability_out(info,p,q,law,fit,chance):
    models,sign,rate=fit
    v,b,tags=info
    extension=p.new_zeros((len(p),10),dtype=torch.float64)
    joint=p.new_zeros((len(p),5),dtype=torch.float64)
    for k in (0,1):
        inside=tags==bool(k)
        if not inside.any():
            continue
        _,features,*_=C.adjust(p[inside].double(),q[inside],(v[inside],b[inside]),law[k][0])
        fn,constant,combined=models[k]
        joint[inside]=C.success(torch.cat((features,chance[inside,:5]),1),combined)
        extension[inside]=torch.cat([C.success(features,fn),constant.expand(len(features),-1)],1)
    return torch.cat((extension,C.success(q[:,6:9].double(),sign),rate.expand(len(p),-1),chance,joint),1)


def full(net,x):
    vals,probes,base,unc,scales=[],[],[],[],[]
    for part in x.split(D.QUANTUM):
        assert part.is_contiguous()
        pred,q=net(part)
        vals.append(pred/40.)
        probes.append(q[:,:9].contiguous())
        base.append(q[:,9:169].contiguous()/40.)
        unc.append(net.recoverable(part,pred,q).double())
        scales.append(net.structure(part,q))
    return tuple(torch.cat(v)for v in (vals,probes,base,unc,scales))


def inference(net,arm,test,cal,device):
    z,b,_=test
    x,a,y,_=cal
    warm=D.compare(net,x[:17],False)
    start=stamp(device)
    if arm==P.NOMINEE:
        p,q,_,prior,_=full(net,x)
    else:
        p,q,_=D.batches(net,x,False)
    post=stamp(device)
    law=C.fit(a,C.core(p),q[:,:6],y)
    if arm==P.NOMINEE:
        extra=probability_raw(a,C.core(p),q,y,law,prior[:,:5])
    t=stamp(device)
    if arm==P.NOMINEE:
        p,q,base,chance,info=full(net,z)
    else:
        p,q,base=D.batches(net,z,arm in P.ADDED)
    end=stamp(device)
    result=C.apply(b,C.core(p),q[:,:6],law)
    if arm==P.NOMINEE:
        result=torch.cat([result,probability_out(b,C.core(p),q,law,extra,chance)],1)
    done=stamp(device)
    assert torch.isfinite(p).all() and torch.isfinite(q).all()
    # Physical frame and label-blind natural order are restored only
    # for export, after computing and calibrating every prediction.
    j=order() if len(z)==Q.TOTAL else np.arange(len(z))
    fields=dict(deep=C.core(p).cpu().numpy()[j],factor=result[:,0].cpu().numpy()[j],
                strip=p.cpu().numpy()[j[:Q.PUBLIC]])
    if arm in P.ADDED:
        assert torch.isfinite(base).all() and base.shape==p.shape
        fields.update(logits=q.cpu().numpy()[j],base=C.core(base).cpu().numpy()[j])
        fields.update(update=fields["deep"].astype(float)-fields["base"].astype(float))
    if arm==P.NOMINEE:
        fields.update(features=result.cpu().numpy()[j],law=info.cpu().numpy()[j[:Q.PUBLIC]],
                      baseline=base.cpu().numpy()[j[:Q.PUBLIC]])
    verify(fields,arm,len(z))
    report=dict(cal_pass=post-start,cal_fit=t-post,predict=end-t,adjustment=done-end,
                warm=warm,amplitude=[float(s[0][1])for s in law],
                cap=[float(s[0][2])for s in law],rate=[s[-1].tolist()for s in law])
    return fields,report


def restore(file,mode,arm,device):
    model,_=U.create(mode,arm,None)
    model.load_state_dict(D.state(file),strict=True)
    model.to(device).eval()
    assert np.array_equal(model.core.cpu().numpy(),I.CORE)
    return model


def issue(home,code,slot,i,item,budget,test,cal,device):
    m,arm,seed=item
    path=P.record(home,code,item)
    upstream=code if arm in P.ADDED else H.TRAIN
    q=T.read_record(path,upstream,item,slot,verify=False)
    assert q["index"]==i
    out=P.predict_root(home,code)
    name=P.R.key(*item,budget)
    f=out/(name+".npz")
    log=out/(name+".json")
    base=dict(code=code,slot=slot,index=i,train=H.checksum(path),budget=budget,arm=arm,
              mode=m,seed=seed,input=test[-1],cal=cal[-1],weights=q["weights"][budget])
    if log.exists():
        d=json.loads(log.read_bytes())
        assert d["data"]==H.checksum(f) and all(d[k]==v for k,v in base.items())
        return
    checkpoint=T.statefile(path,budget)
    assert H.checksum(checkpoint)==base["weights"]
    t=D.stamp(device)
    net=restore(checkpoint,m,arm,device)
    t1=D.stamp(device)
    fields,stats=inference(net,arm,test,cal,device)
    if f.exists():
        with np.load(f,allow_pickle=False)as z:
            assert set(z.files)==set(fields) and all(np.array_equal(z[k],v)for k,v in fields.items())
    else:
        H.dump(f,**fields)
    digest=H.receipt(log,dict(**base,**stats,load=t1-t,data=H.checksum(f)))
    print("exported",name,digest[:12],round(time.monotonic()-t,3),flush=True)


@torch.no_grad()
def main(home,code,slot,public,paired):
    import fcntl
    assert os.environ["CUDA_VISIBLE_DEVICES"]==str(slot%4)
    T.pinned(home,code)
    P.check()
    torch.set_num_threads(1)
    out=P.predict_root(home,code)
    out.mkdir(parents=True,exist_ok=True)
    mode=P.MODES[slot%2]
    print("queued",slot,code,time.time(),flush=True)
    with (home/f"tenth{slot}.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        assert all(P.record(home,code,item).exists() for _,item in P.alljobs(slot))
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        assert "A800" in torch.cuda.get_device_name()
        print("ready",slot,mode,time.time(),flush=True)
        test,cal=data(home,mode,public,paired,"cuda")
        print("loaded",slot,mode,test[-1],cal[-1],flush=True)
        failed=[]
        for j,(i,item) in enumerate(P.alljobs(slot)):
            for b in P.CLOCKS:
                try:
                    issue(home,code,slot,i,item,b,test,cal,"cuda")
                except Exception:
                    traceback.print_exc()
                    failed.append((j,b))
                    print("fault",slot,item,b,flush=True)
            if j%8==7:
                gc.collect()
                print("progress",slot,j+1,len(failed),time.time(),flush=True)
        if slot//2<len(D.N.NAMES):
            k=D.N.NAMES[slot//2]
            try:
                D.N.run(home,mode,k,test[0].cpu().numpy(),out,code)
            except Exception:
                traceback.print_exc()
                failed.append((k,slot))
        print("finished",slot,len(failed),failed,time.time(),flush=True)
        if failed:
            raise RuntimeError(failed)


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4],sys.argv[5])
