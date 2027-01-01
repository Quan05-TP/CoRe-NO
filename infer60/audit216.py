"""H216. Isolate the request vs batch-shape tests of H214."""
from .audit214 import *
from . import predict215 as sol


def verify(root,home):
    torch.manual_seed(214013)
    p=95
    def rand(*shape):return torch.randn(*shape,device=dev,dtype=D)
    for shape in [(5,170,p+e.F),(5,p+e.F,1),(5,16,p+e.F),(2,8,75,51),(2,2,8,75)]+[(240,),(3,6),(3,81)]*3:rand(*shape)
    xy,uniq,p,_,_=e.d.layout(128)
    xy=torch.as_tensor(xy,dtype=D,device=dev)
    phase=(xy[:,0]+xy[:,1]*2.)*(2.*np.pi/128.)
    h=(phase.sin()+.25*(phase*.5).cos())[None]*torch.exp(-.012*xy[:,2])[None]+.0001*rand(2,len(xy))
    q=.1*rand(2,2,75)
    h2=h.clone()
    h2[1]*=.8
    q2=q.clone()
    q2[:,1:]*=3.
    q2[1]*=.05

    rows=[]
    for key,fn in [("batch",lambda x,y:w.solve(x,y,128)),
                   ("batch7",lambda x,y:w.solve(x,y,128,7,.132,1,6)),
                   ("solo",lambda x,y:sol.solo(x,y,128,"base",[])),
                   ("solo_fine",lambda x,y:sol.solo(x,y,128,"fine",[]))]:
        a,d=fn(h,q)[:2]
        for name,x,y in (("same",h,q),("query",h,q2),("other",h2,q),("both",h2,q2),("single",h[:1],q[:1])):
            b,c=fn(x,y)[:2]
            z=(a[0,0]-b[0,0]).abs()
            held=bool(key.startswith("solo")or name in ("same","query"))
            rows.append(dict(mode=key,replacement=name,first=int(d[0,0,12]),peer=int(c[-1,0,12]),
                             max=float(z.max()),PRESS=float(z[0].max()),maxInfo=float((d[0,0]-c[0,0]).abs().max()),invariant=int(held)))
            print(key,name,float(z.max()),float(z[0].max()),flush=True)
    table(root/"audit.csv",rows)
    archive(home,root,["audit.csv"],"pack216_")
    assert all(v["max"]<1.e-9 and v["maxInfo"]<1.e-8 for v in rows if v["invariant"])


if __name__=="__main__":
    verify(Path(sys.argv[1]),Path(sys.argv[2]))
