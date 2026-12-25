"""Identical sampled examples for each layout, including fixed controls."""
import json,time
import numpy as np
import torch
from escape30 import budget
from resolve31 import learn
from . import data as D, design as B, gaussian as G

SEED=324701
LAWS=("Layer","Gauss","Shot","flow")


def plans(root):
    p=B.load(root/"layouts.json")
    q=B.load(root/"tracks.json")
    assert set(q["TracksS"])==set(q["TracksA"])
    return dict(**p,**{k:v for k,v in q.items()if k!="TracksS"})


def source(root,device="cuda"):
    out=[]
    for name in LAWS:
        with np.load(root/(name+"Study.npz"))as d:
            data=d["values"]
        # The quartet structure in flow comprises four views of one
        # start. Keep all four members on one side of every split.
        if name=="flow":
            data=data.swapaxes(2,3).reshape(-1,4,493)
        assert data.shape[1:]==(4,493)
        v=torch.tensor(data,device=device)
        if name=="Shot":
            # The training simulator has a varying source amplitude.
            # Use only the common 16 readings for this shared rescaling.
            p=v.index_select(2,torch.tensor(D.START,device=device))
            f=p.std(2).mean(1,keepdim=True).clamp_min(.02)
            v=v*(.03/f)[:,:,None]
        out.append(v)
    # The matched readers compute separate contrast energies for
    # three streams. Combine the two wave media in one equal mixture.
    return [torch.stack(out[:2],1).flatten(0,1),out[2],out[3]]


def select(bank,layout):
    z=[]
    for v in bank:
        idx=torch.as_tensor(np.r_[layout,np.arange(333,493)],device=v.device)
        z.append(v.index_select(2,idx))
    return z


def testset(root):
    return [("Cal",*row)for row in G.chunks(root,"Cal")]+[
              ("Eval",*row)for row in G.combined(root)]


def fit(style,data,seed,layout,steps=4096,batch=24,cap=9.,quantum=256,lr=.00046):
    assert len(data)==3 and all(z.shape[1:]==(4,235)for z in data)
    cost=dict(limit=cap,fixed=steps,batch=batch,quantum=quantum,
              maximum=steps*8,lr=lr)
    if style.startswith("H31"):
        assert np.array_equal(layout,D.FIXED)
        return learn.fit(style[3:],seed,data,**cost)
    from . import nonlinear as N
    return budget.fit(lambda:N.Reader(style,data,layout),N.loss,data,seed,**cost)


@torch.no_grad()
def evaluate(model,layout,tests):
    model.eval()
    assert len(layout)==75
    for split,k,(x,y),groups in tests:
        v=torch.as_tensor(x[:,layout],device="cuda")
        ans=[model(a)[0][:,D.I.CORE.tolist()]/40. for a in v.split(512)]
        q=torch.cat(ans).cpu().numpy()
        assert q.shape==y.shape and np.isfinite(q).all()
        yield split,k,G.stats(y,q),q


def run(root,dest,arms,seed=SEED,**opts):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    dest.mkdir(exist_ok=True,parents=True)
    plan=plans(root)
    bank=source(root)
    tests=testset(root)
    for style,label in arms:
        name=style+"_"+label+"_"+str(seed)
        target=dest/(name+".csv")
        if target.is_file():continue
        print("fit",name,opts,flush=True)
        layout=plan[label]
        data=select(bank,layout)
        model,info,states=fit(style,data,seed,layout,**opts)
        (dest/(name+".json")).write_text(json.dumps(info,indent=1)+"\n",encoding="utf8")
        rows=[]
        forecast={}
        for checkpoint,weights in states.items():
            model.load_state_dict(weights)
            predictions={}
            for split,k,m,q in evaluate(model,layout,tests):
                rows.append(dict(seed=seed,model=style,layout=label,budget=checkpoint,
                        steps=info["used"][checkpoint][0],seconds=info["used"][checkpoint][1],
                        split=split,panel=k,**m))
                forecast[checkpoint+split+k]=q
                if split=="Eval":predictions[k]=round(float(m["skill"]),2)
            print("eval",name,checkpoint,predictions,flush=True)
        torch.save(dict(states=states,meta=info,layout=layout.tolist()),dest/(name+".pt"))
        np.savez(dest/(name+".npz"),**forecast)
        G.save(target,rows)
        del model,data,states,weights
        torch.cuda.empty_cache()
