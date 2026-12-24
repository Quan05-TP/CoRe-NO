"""Check spatial support of the registered PIV windows, using flags only."""
from pathlib import Path
import sys,io
import numpy as np
from .motion import RAY,starts,get,block,uniform
from horizon27.sampling import SITES


def support(row):
    root,parts,key,n,url,begin,name,i,fs,meta=row
    start=fs[0].header_offset+begin
    length=fs[-1].header_offset+begin-start+fs[-1].compress_size+512
    data=get(parts,url,n,start,length,workers=1)
    x,y=(112,91) if key=="5p1e5" else (84,68)
    flags=[]
    for f in fs:
        bb=block(data[f.header_offset+begin-start:],f)
        v=np.loadtxt(io.BytesIO(bb),skiprows=4,usecols=6).reshape(y,x).T
        valid=v[:106,:88] if x==112 else v[1:79,:66]
        assert np.isin(valid,[0,1]).all()
        a,b=[uniform(k)>0 for k in valid.shape]
        flags.append(a.astype(int)@(1-valid)@b.T)
    z=np.stack(flags)
    i,j,t=SITES.T
    return np.asarray([z.sum(),z[4+t,i,j].sum(),z[-5:,8:12,5:15].sum(),
                       z[-2:,8:12,8:12].sum()],dtype=int)


def check(root,src):
    import json
    from response26.plan import H
    out={}
    for k in RAY:
        answers=[]
        for row in starts(root,src/"parts",k):
            result=support(row)
            name=row[6]
            record=json.loads((root/"index"/(name+".json")).read_bytes())
            assert sum(record["facts"]["invalid"])==result[0]
            out[name]=result.tolist()
            answers.append(result)
        print(k,np.sum(answers,axis=0),(np.stack(answers)>0).sum(0),flush=True)
    return out


if __name__=="__main__":
    from response26.plan import H
    print(H.receipt(Path(sys.argv[3]),check(*map(Path,sys.argv[1:3]))))
