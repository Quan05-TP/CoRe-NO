"""A field, decisions and an entire scoring run constructed from artificial inputs."""
import torch,numpy as np
from reach53.budget import configure
from reach53.aperture_reader import Chord
from . import laws72 as pde, compare72 as c, evidence72 as e, radial72 as net
from . import sim72 as sim, action72 as pol, statistics72 as st, score72 as sc, report72 as report
from . import transport72 as tr, audit69


def generated():
    # One interior perturbation must be invisible to each sensor stream.
    for g in pde.GAPS:
        ix=pde.addr(g,"cpu")
        i,j,k=ix["answer"][0,0,-1].tolist()
        for key in ("pilot","history","extra"):
            # This check applies to one hole. Neighboring problems are isolated.
            assert not (ix[key][0]==torch.tensor([i,j,k])).all(-1).any()
        r,x,y=sim.random.source_book("Cavity",g)
        assert set(r[:,2])==set(range(20))and r[:,2].max()<min(pde.END)-4
        for side in (-1,1):
            rows=tr.geometry(g,"cpu",side)[0]
            assert ((r[rows.numpy()][:,:,:,0]+.5)*side>0).all()


@torch.no_grad()
def isolate(device):
    anchor=Chord("SelfScale").to(device).eval()
    obs=(anchor,{k:pol.Choice(k).to(device).eval()for k in pol.NAMES})
    reader=(anchor,{k:net.Project(k).to(device).eval()for k in net.HEADS})
    for g in (4,14):
        n,m=3,4
        h=torch.randn((n,len(sim.random.source_book("Cavity",g)[0])),device=device)
        x,y=e.gather(h,g)
        q=torch.randn(n,m,6,75,device=device)
        q[...,:27]=q[:,:,:1,:27].clone()
        m0=sim.maps(h,g)
        pil=q[:,:,0,:27]
        before=pol.history(g,x,y,m0,pil,anchor)
        cost,z=c.actions(g,h,x,y,pil,obs)
        value,aux=c.read(g,h,x,y,q,reader)
        assert cost.shape==(n*m,len(c.ANEW)) and z.shape==(n*m,6,c.CASE)
        assert value.shape==(n*m,6,len(c.RNEW),16)and aux.shape==(n*m,6,c.RESULTS)
        assert (z[:,:,0].argmin(-1)==cost[:,0]).all()
        for a in range(6):
            f,_=e.encode(g,a,x[:,:,a],y,q[:,:,a],m0,anchor)
            torch.testing.assert_close(f[:,:,:pol.FEATURES],before[:,:,a],
                   atol=3.e-4,rtol=3.e-4)
        change=q.clone()
        change[:,1:]*=-4.
        change[:,0,1:,27:]+=7.
        other=c.read(g,h,x,y,change,reader,variants=())[0]
        torch.testing.assert_close(value[::m,0,:other.size(2)],other[::m,0],atol=1.e-6,rtol=1.e-5)
        # Removing all history from a field or policy must remove all effects.
        h2=torch.randn_like(h)
        x2,y2=e.gather(h2,g)
        n2=c.read(g,h2,x2,y2,q,reader,variants=())[0]
        j=net.HEADS.index("NoPast")
        torch.testing.assert_close(n2[:,:,j],value[:,:,j],atol=2.e-6,rtol=2.e-5)
        b2=pol.history(g,x2,y2,sim.maps(h2,g),pil,anchor)
        for key,left,right in (("NoRecord",before,b2),
                 ("NoCurrent",before,pol.history(g,x,y,m0,-torch.randn_like(pil),anchor))):
            model=obs[1][key]
            torch.testing.assert_close(model(left.flatten(0,1))[0],model(right.flatten(0,1))[0])
        print("isolated",g,len(c.READERS),len(c.ACTIONS),flush=True)


def scores(device):
    n,m,nc=144,2,1
    rows=n*m*nc
    args=dict(device=device,dtype=torch.double)
    y=torch.randn(rows,16,**args)
    field=torch.randn(rows,6,len(c.READERS),16,**args)
    field[:,:,c.READERS.index("OldZero")]=0.
    field[:,:,c.READERS.index("OldNoHistory")]=field[:,:,c.READERS.index("OldScoreField")]
    a=torch.randint(6,(rows,len(c.ACTIONS)),device=device)
    a[:,c.FIXED]=torch.arange(6,device=device)
    w=torch.rand(rows,6,c.RESULTS,**args)
    z=torch.rand(rows,6,c.CASE,**args)
    a[:,0]=z[:,:,0].argmin(-1)
    w[:,:,:20]=w[:,:,:20].view(rows,6,4,5).softmax(-1).flatten(2)
    c.confirm(dict(choice=a.byte().cpu().numpy(),estimate=z.cpu().numpy()),rows,True)
    c.confirm(dict(field=field.cpu().numpy(),audit=w.cpu().numpy()),rows,False)
    rep,err=sc.reduce(field,y,a,n,m,nc)
    out,selection,_,bands=sc.diagnostics({},field,y,a,err,w,z)
    assert len(bands)==4 and len(selection)==35
    ref=audit69.direct(lambda j:field[:,j].cpu().numpy(),y.cpu().numpy(),a.cpu().numpy(),
                      np.arange(0,rows,nc*m),m,c.READERS,c.ACTIONS)
    exact={k:v.cpu().numpy()for k,v in rep.items()}
    print("check",audit69.compare(ref,exact),flush=True)
    raw={k:np.stack([v for _ in range(8)])for k,v in exact.items()}
    s,plans=st.plan(12)
    effects=[]
    for view in st.VIEWS+st.NAMES:
        r=st.matrices(raw,view,s,plans["Balanced"][0],device)
        # Independent ratio at the original unit weights.
        np.testing.assert_allclose(r[0].cpu().numpy(),st.slice_scores(raw,view,slice(None)).mean(0))
        scores=torch.stack([r,r])
        for tick in st.TICKS:
            for g in st.GAPS:
                for scheme in st.SCHEMES:
                    q,seeds=st.compare(view,tick,g,scheme,scores)
                    effects.extend(q)
        if view=="joint":
            assert np.isscalar(r.shape[1])and r.shape[1]==27715
            for i,j in [(0,0),(5,13),(77,7),(240,114)]:
                oracle=ref["grid"][:,i,j].sum(0)/ref["target"].sum(0)
                np.testing.assert_allclose(r[0,len(c.ACTIONS)*i+j].cpu().numpy(),oracle)
        if view=="paid":detail=st.describe({k:raw for k in st.PRIMARY},view,tick,g)
        print("view",view,len(q),len(r[0]),flush=True)
    gr=[dict(gap=g,clock=t,panel=p,coverage=u,reference="Flat",accept_cost=1.)
        for t in st.TICKS for p in st.PRIMARY for g in st.GAPS for u in (.5,1.)]
    summary,rules=report.assess(effects,detail["grouped"],gr)
    assert all(not a["passed"]for a in summary.values())
    print("checked H72",len(effects),len(rules),flush=True)


if __name__=="__main__":
    import sys
    device=sys.argv[1]if len(sys.argv)>1 else "cpu"
    configure()
    torch.manual_seed(753136)
    generated()
    tr.checks(device)
    isolate(device)
    scores(device)
