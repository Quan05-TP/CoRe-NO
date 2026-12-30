"""Raw end-to-end check against released H74. Never load H75 test data."""
from pathlib import Path
import sys,torch,numpy as np
from . import compare75 as c, transfer75 as tr, score75 as s
from . import pilot75 as old
from reach53.budget import configure,clock


@torch.no_grad()
def run(home,i):
    configure()
    g=(14,4)[i//2%2]
    p=old.db.SIM[i%2]
    df=old.old.card(home,"field",old.KEY)[0]
    def load(k):return old.db.data(home,"field",df,p,1,g,k)[:48]
    t=("fixed","time")[i//4]
    h,x,v,y=map(load,("history","pilot","extra","answer"))
    mod=c.build(home,i,t,"buy")
    act=tr.acquire(g,h,x,mod)
    c.validate(act,"buy")
    val=act["action"]
    mod=c.build(home,i,t,"read")
    pred=[]
    signal=[]
    for j in range(3):
        q=tr.join(x,v[:,:,j])
        legacy=c.baseline(q,g,j)
        z,u=tr.predict(g,h,q,mod,j,legacy)
        pred.append(z)
        signal.append(u)
    data=dict(field=np.stack(pred,2),signal=np.stack(signal,2))
    c.validate(data,"read")
    arg=data["field"],y,val.astype("int64")
    def tensor(z):return torch.as_tensor(z,device="cuda")
    f,q,a=map(tensor,arg)
    panel,e=s.reduce(f,q,a)
    diff=s.verify({k:v.cpu().numpy()for k,v in panel.items()},s.cpu(*arg))
    assert diff<2.e-9
    out=s.diagnose(dict(gap=g,record=p),f,q,a,e,tensor(data["signal"]),tensor(act["risk"]),None)
    assert len(out["calibration"])==20
    print("valid",p,g,val.shape,data["field"].shape,diff,len(out["value"]),flush=True)
    # Sign and order invariants on raw observations.
    u=tensor(h)
    pilot=tensor(x)
    z=c.shell.fit(g,u)
    a=c.score(g,z,pilot)[0]
    zz=c.shell.fit(g,-u)
    b=c.score(g,zz,-pilot)[0]
    torch.testing.assert_close(a,b)
    v=tensor(np.concatenate((x,v[:,:,0]),-1))
    m=c.continuation(g,0,z,v)[0]
    torch.testing.assert_close(m,-c.continuation(g,0,zz,-v)[0])
    # Cross-batch leakage would change at least one result here.
    solo=c.continuation(g,0,c.shell.fit(g,u[:1]),v[:1,:1])[0]
    torch.testing.assert_close(solo,m[:1,:1],rtol=1.e-8,atol=1.e-9)
    trial=c.conf.probability(g,0,z,v,m[...,0,:],[m[...,1,:],m[...,0,:]])
    other=c.conf.probability(g,0,z,v,m[...,1,:],[m[...,0,:]])[...,0]
    assert (trial[...,1]==0.).all()
    np.testing.assert_allclose((trial[...,0]+other).cpu().numpy(),1.,atol=1.e-9)
    print("end",i,flush=True)


if __name__=="__main__":
    job,i,path=sys.argv[1:]
    run(Path(path),int(i))
