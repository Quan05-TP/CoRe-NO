"""Historical-only local pilots. No claim of independent replication."""
from ..h17 import sandbox,archive,matrix
from ..h15 import fit,operator
from ..h15.source import rms,norm
from . import moments,losses,scattering,advance,pencil
import sys,json,time,torch
from pathlib import Path

def make(name,arm,data):
    fam,kind=(arm+".").split(".")[:2]
    if fam=="Adapted":
        from . import references
        return references.build(name,kind)
    if fam=="Dual":
        from . import blend
        return blend.build(name,kind,data)
    if fam=="Rim":
        from . import boundary
        return boundary.build(name,kind,data)
    if fam=="Relay":
        from . import revision
        return revision.build(name,kind,data)
    if fam=="Transfer":
        from . import exchange
        return exchange.build(name,kind,data)
    if fam=="Opening":
        from .aperture import build
        return build(name,kind,data)
    if fam=="Surface":return moments.build(name,kind,data)
    if fam=="Pencil":return pencil.build(name,kind,data)
    if fam=="Advance":return advance.build(name,kind,data)
    if fam=="Triad":return scattering.build(name,kind,data)
    return matrix.network(name,arm,data)

@torch.no_grad()
def score(m,x,y):
    z,s=norm(x)
    pred=fit.evaluate(m,z)*s
    return round(float(100.-100.*rms(pred-y).mean()/rms(y).mean()),4)

def run(root,seconds,seed,arms):
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        for name in matrix.PLANS:
            d=sandbox.parts(root,name)
            external=archive.load(root,name)
            for arm in arms:
                fit.seedall(seed)
                torch.cuda.empty_cache()
                start=time.monotonic()
                label,_,key=arm.partition("+")
                m=make(name,label,d).cuda()
                def obj(m,a,y):return losses.risk(m(a),y,key) if key else m.objective(a,y)
                r,_,_=fit.train(m,losses.annotated(d["fit"])if key else d["fit"],d["dev"],seed,arm,cap=seconds,base=fit.elapsed(start),
                    batch=320,limit=180000,formal=True,anneal=True,warm_lr=.00135,fixed_steps=512,
                    objective=obj if key or hasattr(m,"objective")else None)
                results={k:score(m,*v)for k,v in external.items()}
                print(json.dumps(dict(plan=name,model=arm,dev=round(r["dev"],6),steps=r["steps"],
                    chosen=r["chosen"],seed=seed,results=results)),flush=True)
                del m,r
if __name__=="__main__":run(Path(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]),sys.argv[4:])
