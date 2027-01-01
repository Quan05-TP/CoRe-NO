"""Post hoc directional resolution check with paired locations on the archived pressure data."""
import sys
from pathlib import Path
import numpy as np
from . import measure448 as m,bank441 as bank
from .registry import ar,table
from .report69 import archive
ROOT="directions477a"
LOCK="8dc79cc0cb663f29a0b8a5c25a62658be7ace075de76cfb4a787e03b20e8309d"
ARMS=("joint","gradient","no_map","unet","ADMM")
def feature(root,doc,name):
    file=root/(name+".npz")
    assert ar.stamp(file)==doc["files"][file.name]
    with np.load(file,allow_pickle=False)as f:return f[f.files[0]]
def compare(home):
    p=home/m.ROOT
    assert ar.stamp(p/"sealed.json")==LOCK
    q=ar.get(p/"sealed.json")
    assert ar.stamp(p/"private.npz")==q["private"]
    with np.load(p/"private.npz",allow_pickle=False)as z:keep=z["clean"];group=z["group"]
    seal,pr=m.predictions(home)
    assert seal==q["source"]
    y,_=m.targets(home)
    assert ar.sha(y.tobytes())==q["targets"]
    b=home/bank.ROOT
    assert ar.stamp(b/"sealed.json")==ar.get(home/m.f.ROOT/"sealed.json")["test"]["source"]
    doc=ar.get(b/"sealed.json")
    maps=feature(b,doc,"stat").reshape(13,-1)
    diag=np.diag(feature(b,doc,"G")).copy()
    idx=[m.METHODS.index(k)for k in ARMS]
    err=pr[1,idx].reshape(len(idx),3,len(y),-1)-y.reshape(1,1,len(y),-1)
    return keep,group,maps,diag,y.reshape(len(y),-1),err
def evaluate(home):
    root=home/ROOT;root.mkdir(exist_ok=True)
    keep,group,maps,diag,y,err=compare(home)
    t=np.arange(12,116)
    i,j=np.meshgrid(t,t,indexing="ij")
    origin=(128*i+j).ravel()
    result=[];gain=[]
    for cohort,selected in (("official",np.ones(len(y),bool)),("screened",keep)):
        w=m.cluster_weights(group[selected],np.random.default_rng(5732))
        for v,k in enumerate((1,4,12)):
            pts=origin[:,None]+k*np.array([1,128,129,127])[None,:]
            score=maps[1+4*v:5+4*v,origin].T
            measures={"resolution":score,"column":diag[pts],"pixel":maps[0,pts]}
            for name,quantity in measures.items():
              for subtype,span in (("axis",slice(0,2)),("diagonal",slice(2,4))):
                values=quantity[:,span]
                tag=name+"_"+subtype
                # Compare the same origin, separation class and fixed set of possible directions.
                pairs=[]
                for opt in (np.argmax,np.argmin):
                    pos=pts[:,span][np.arange(len(origin)),opt(values,axis=1)]
                    den=np.square(y[selected][:,origin]-y[selected][:,pos]).mean(-1,dtype=np.float64)
                    losses=[]
                    for u in range(len(ARMS)):
                        a=err[u][:,selected]
                        losses.append(np.square(a[:,:,origin]-a[:,:,pos]).mean((0,2),dtype=np.float64))
                    pairs.append((den,np.array(losses)))
                (hi,ph),(lo,pl)=pairs
                weights=np.vstack([np.ones((1,len(hi)))/len(hi),w])
                good=np.sqrt((weights@ph.T)/(weights@hi)[:,None])
                bad=np.sqrt((weights@pl.T)/(weights@lo)[:,None])
                for h,key in enumerate(ARMS):
                    row=dict(split=cohort,step=k,rule=tag,method=key,n=len(hi))
                    d=bad[1:,h]-good[1:,h]
                    result.append(dict(**row,good=good[0,h],bad=bad[0,h],pct=100*(bad[0,h]-good[0,h])/bad[0,h],
                               low=np.quantile(d,.025),high=np.quantile(d,.975),
                               raw_good=np.sqrt(ph[h].mean()),raw_bad=np.sqrt(pl[h].mean()),
                               signal_good=np.sqrt(hi.mean()),signal_bad=np.sqrt(lo.mean())))
                    if h==0 and cohort=="screened":print(k,tag,np.round([good[0,h],bad[0,h],result[-1]["pct"],result[-1]["low"],result[-1]["high"]],6))
                for h,key in enumerate(("high","low")):
                    stats=good if h==0 else bad
                    for other in (1,2,3):
                        delta=stats[:,other]-stats[:,0]
                        gain.append(dict(split=cohort,step=k,rule=tag,subset=key,rival=ARMS[other],gap=delta[0],
                             pct=100*delta[0]/stats[0,other],low=np.quantile(delta[1:],.025),high=np.quantile(delta[1:],.975)))
    files=["direction.csv","effect.csv"]
    table(root/files[0],result);table(root/files[1],gain)
    ar.put(root/"sealed.json",dict(source=LOCK,post_hoc=True,files={k:ar.stamp(root/k)for k in files}))
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,[*files,"sealed.json"],"pack477_")
if __name__=="__main__":evaluate(Path(sys.argv[1]))
