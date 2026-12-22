"""Does interpolation on the visible ring identify an interior predictor?

No influence on any forecast. Compare 16 fixed linear charts derived
from one source covariance atlas. Every query uses the same input. The
best station chart is an exterior diagnostic, never a competing reader.
"""
import json,sys
from pathlib import Path
import numpy as np,torch
from scipy.stats import rankdata
from observatory.h15 import operator as op,reader,formal
from observatory.h15.ranges import read,sha,write,npfile
from . import blind_protocol as B,seal,outcomes

def export(root,folder):
    # Run on the GPU host after sealing. Reads no outcomes.
    sealfile=root/"seal.json"
    record=seal.doc(sealfile)
    tags={}
    for plan in B.PLANS:
        key=B.key("both",plan,B.SEEDS[0],"Packet.Full")
        rel="weights/main/"+key+".json"
        if record["files"][rel]!=sha((root/rel).read_bytes()):raise ValueError("receipt")
        rec=seal.doc(root/rel)
        w=formal.checked((root/rel).with_suffix(".pt"),rec["sha"])
        arr=w["buffers"]["filters"].numpy()
        if arr.shape!=(75,16*166):raise ValueError("filter layout")
        path=folder/(plan+".npz")
        npfile(path,filters=arr)
        tags[plan]=dict(weights=rec["sha"],filters=sha(path.read_bytes()),receipt=rel)
    write(folder/"atlas.json",dict(tags=tags,seal=sha(sealfile.read_bytes())))

def maps(plan,filters):
    a=filters.T.astype("f8").reshape(16,166,75)
    r=a[:,75:150]
    diagonal=r.diagonal(axis1=1,axis2=2)
    if np.min(diagonal)<=0.:raise ValueError("invalid residual map")
    # De-standardize each conditional error. Force a zero column block
    # for every history at the target station, even under float rounding.
    e=np.eye(75)[None]-r/diagonal[:,:,None]
    s=op.stations(reader.geometry(plan))
    share=s.T@s
    if np.max(np.abs(e*share[None]))>5.e-5:raise ValueError("station leakage")
    p=e*(1.-share[None])
    p=p/p.sum(-1,keepdims=True)
    ref=(1.-share)/(1.-share).sum(-1,keepdims=True)
    return p,a[:,150:],ref

def row_stats(r):
    q=rankdata(r,axis=1)
    v=q-q.mean(1,keepdims=True)
    return v/np.sqrt((v*v).sum(1,keepdims=True)).clip(1.e-14)

def report(x,y,plan,filters):
    p,k,ref=maps(plan,filters)
    def rmse(a):return np.sqrt((a*a).mean(-1))
    # Linear maps are fitted before receiving any test data. Neither x
    # nor its centering or scaling is used to construct the omission maps.
    edge=rmse(np.einsum("nd,jtd->njt",x,p)-x[:,None])
    null=rmse(x@ref.T-x)
    pred=np.einsum("nd,jtd->njt",x-x.mean(1,keepdims=True),k)
    deep=rmse(pred-y[:,None,:])
    rows=np.arange(len(x))
    sid=edge.argmin(1)
    did=deep.argmin(1)
    oracle=deep.min(1)
    uni=deep.mean(1)
    chosen=deep[rows,sid]
    # These oracle quantities never enter an evaluation ranking.
    corr=(row_stats(edge)*row_stats(deep)).sum(1)
    def gain(a,b):return float(100.*(1.-a.mean()/max(1.e-15,b.mean())))
    return dict(n=len(x),edge_fixed_vs_mean=gain(edge,null),edge_min_vs_mean=gain(edge.min(1),null),
        deep_selected_vs_uniform=gain(chosen,uni),deep_selected_vs_hold=gain(chosen,rmse(y)),
        deep_uniform_vs_hold=gain(uni,rmse(y)),deep_oracle_vs_uniform=gain(oracle,uni),
        mean_rank_correlation=float(corr.mean()),exact_chart=float((sid==did).mean()),
        fraction_of_available=float((uni-chosen).mean()/max(1.e-15,(uni-oracle).mean())))

def analyze(root,replay,pin,folder,dest):
    d=outcomes.load(root,replay,pin)
    side=seal.doc(folder/"atlas.json")
    if side["seal"]!=pin:raise ValueError("seal")
    results={}
    for name in B.PLANS:
        spec=side["tags"][name]
        if spec["weights"]!=seal.doc(replay/spec["receipt"])["sha"]:raise ValueError("snapshot")
        f=folder/(name+".npz")
        if sha(f.read_bytes())!=spec["filters"]:raise ValueError("atlas")
        filters=read(f)["filters"]
        x=d["inputs"][name].astype("f8")
        results[name]={k:report(x[i],d["response"][i],name,filters)for k,i in d["subsets"].items()}
    write(dest,dict(evidence=side,metrics=results))

if __name__=="__main__":
    if len(sys.argv)==3:export(Path(sys.argv[1]),Path(sys.argv[2]))
    else:analyze(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),Path(sys.argv[5]))
