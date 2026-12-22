"""Independent validation of conditional laws; never reads hidden test files."""
import time,sys,json,numpy as np,torch
from pathlib import Path
from . import laws,plans,source,mixture
from .source import rms,norm,read
from .probe import score

def one(x,y,library):
    res={}
    z,sd=norm(x)
    for kind,op in library.items():
        mu,q,logit,p=laws.posterior(z,op)
        for t in (1.,2.,4.):
            if t!=1 and len(op["prec"])==1: continue
            prob=torch.softmax(logit/t,-1)
            a=(mu*prob[:,:,None]).sum(1)
            var=(prob[:,:,None]*(mu-a[:,None]).square()).sum(1).mean(-1,keepdim=True)
            sig=a.square().mean(-1,keepdim=True)
            alpha=sig/(sig+var+.00001)
            pred=a*sd
            sd2=torch.sqrt((prob*q*op["resid"].diagonal(dim1=1,dim2=2).mean(-1)).sum(1,keepdim=True).clamp_min(1.e-9)+var)
            scale=rms(a)/sd2
            n=len(x)
            ix=scale.flatten().argsort(descending=True)[:n//4]
            s=score(pred,y)
            h=score(pred[ix],y[ix])
            v=score(alpha*pred,y)
            lower=score(.45*pred,y)
            k=f"{kind}/{int(t)}"
            res[k]=torch.cat((s,h[:1],v[:1],lower[:1]))
    return res

def main(root,slot,part="quick"):
    from . import paired,wide
    menu=paired if part=="wide" else plans
    load=wide.load if part=="wide" else source.load
    torch.set_num_threads(1)
    started=time.monotonic()
    target=root/("survey_"+part)
    target.mkdir(exist_ok=True)
    if part=="quick":
        sets={n:source.arrays([p for p in source.paths(root,n,"fit")if int(p.stem[4:])<52],"cuda") for n in source.FAMILIES}
        valid={n:source.arrays([p for p in source.paths(root,n,"design")if int(p.stem[4:])<52],"cuda")for n in source.FAMILIES}
    else:
        sets={n:load(root,n,"fit")for n in source.FAMILIES}
        valid={n:load(root,n,"design")for n in source.FAMILIES}
    for n in ("oldAcoustic","oldRB"):
        valid[n]=load(root,n,"design")
    for i in range(slot,len(menu.NAMES),8):
        plan=menu.NAMES[i]
        path=target/(plan+".json")
        if path.exists():continue
        index=torch.as_tensor(menu.INDEX[i],device="cuda")
        lib={"Trace2":laws.tensors(laws.condition(laws.covariance(menu.PLANS[i])),"cuda")}
        for n,(x,y)in sets.items():
            z=read(x,index)
            for k in (1,8,24,64):
                lib[n+str(k)]=mixture.fit(z,y,k,iterations=1 if k==1 else 12,seed=443)
        for k in (1,8,24,64):
            lib["union"+str(k)]={a:torch.cat([lib[name+str(k)][a]for name in source.FAMILIES])for a in lib["wave1"]}
            # Compare densities in the original centered coordinates.
            for j,n in enumerate(source.FAMILIES):
                x=read(sets[n][0],index)
                z=norm(x)[0]
                U=torch.eye(75,device="cuda",dtype=torch.float64)[:,:-1]
                U[-1,:]=-1.
                b=torch.linalg.qr(U).Q
                r=z.double()@b
                d=torch.linalg.eigvalsh(r.T@r/len(r)).clamp_min(.0002)
                lib["union"+str(k)]["logdet"][k*j:k*(j+1)]+=d.log().sum()
        rows={}
        for n,(x,y)in valid.items():
            z=read(x,index)
            if not z.isfinite().all():continue
            part_scores=one(z,y,lib)
            rows[n]={k:v.cpu().tolist()for k,v in part_scores.items()}
        path.write_text(json.dumps(rows,allow_nan=False))
        print(plan,round(time.monotonic()-started,2),*(f"{n} {max(z[0]for z in r.values()):.4f}"for n,r in rows.items()),flush=True)
    print("SURVEY COMPLETE",slot,flush=True)

def summary(root,part):
    files=list((root/("survey_"+part)).glob("*.json"))
    data={p.stem:json.loads(p.read_text())for p in files}
    out={}
    for task in ("wave","flow","oldAcoustic","oldRB"):
        a=[(v[0],p,key,*v[1:])for p,row in data.items()if task in row for key,v in row[task].items()]
        for m in ("wave","flow","union","Trace2"):
            which=[r for r in a if r[2].startswith(m)]
            if not which: continue
            b=max(which)
            print(task,m,b[1],b[2],np.round([b[0],*b[3:]],3))
        out[task]=sorted(a,reverse=True)
    (root/("survey_"+part+".json")).write_text(json.dumps(out))
if __name__=="__main__":
    if sys.argv[2]=="summary":summary(Path(sys.argv[1]),sys.argv[3])
    else: main(Path(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:])
