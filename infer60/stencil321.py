"""H321. Controlled solver fingerprints from permitted data.

Fit no generator to hidden values. Test whether local triangulation or a
stopping rule in a sparse solver reproduces the directional error at new
sensors. Clamped exterior degrees of freedom excluded as in H303.
"""
from pathlib import Path
import numpy as np,torch,sys
from . import iter320 as r
from .registry import ar,table
from .report69 import archive
t,b,p,e,a,g,D=r.t,r.b,r.p,r.e,r.a,r.g,r.D
STAGE="stencil321a"
JOBS=tuple((k,kd)for kd in ("cg","diag","bicg","star")for k in g.PANELS)
TOLS=(1.e-3,1.e-4,3.e-5,1.e-5,5.e-6,2.e-6,1.e-6,1.e-7)
FIELDS=("early","future","align","test","gain","raw","shape","late","angle","power","mag","w1","rate")


def cg(mat,b,diag,tol,n):
    x=torch.zeros_like(b);r=b
    y=r*diag
    v=y
    u=(r*y).sum(0,True)
    M=tol**2*b.square().sum(0,True)
    count=torch.zeros_like(M)
    for i in range(n):
        h=mat@v
        act=r.square().sum(0,True)>M
        step=(u/(h*v).sum(0,True).clamp_min(1.e-35))*act
        x=x+step*v
        r=r-step*h
        y=r*diag
        z=(r*y).sum(0,True)
        v=y+z/u.clamp_min(1.e-35)*v
        u=z
        count+=act.double()
    return x,count


def bicg(mat,b,diag,tol,n):
    x=torch.zeros_like(b);r=b
    y=r*diag
    w=1.;alpha=1.;rho=1.
    v=0.;p=0.
    M=tol**2*b.square().sum(0,True)
    count=torch.zeros_like(M)
    def dot(x,y):return (x*y).sum(0,True)
    def safe(z):return torch.where(z.abs()<1.e-34,1.e-34,z)
    for i in range(n):
        active=dot(r,r)>M
        rho1=dot(r,b)
        beta=(rho1/rho)*(alpha/w)
        p=torch.where(active,r+beta*(p-w*v),0.)
        v=mat@p
        alpha=torch.where(active,rho1/safe(dot(b,v)),0.)
        s=r-alpha*v
        z=mat@s
        w=torch.where(active&(dot(s,s)>M),dot(s,z)/safe(dot(z,z)),0.)
        x=x+alpha*p+w*s
        r=s-w*z
        w=safe(w);rho=safe(rho1)
        count+=active.double()
    return x,count


def simulate(z,c,law,rate,kind,tol,edge):
    k=5 if law else 2
    dt=rate/k
    S=r.sparse(z["s"],D)
    M=r.sparse(z["m"],D)
    mat=z["m"]if law else z["m"]+dt*z["s"]
    A=M if law else r.sparse(mat,D)
    diag=torch.as_tensor(mat.diagonal(),device=c.device,dtype=D).reciprocal()[:,None]if kind=="diag"else 1.
    h=z["initial"]@c.T
    x=h[z["ids"]].contiguous()
    bc=h[z["edge"]]*edge[None]
    b=z["forcing"]@bc
    path=[];norm=[]
    step=bicg if kind=="bicg"else cg
    for j in range(17*k):
        if law:
            if j==0:rhs=M@x+b-.5*dt**2*(S@x)
            else:rhs=M@(2.*x-last)-dt**2*(S@x)
        else:
            rhs=M@x
            if j==0:rhs=rhs+b
        xx,n0=step(A,rhs,diag,tol,16 if kind=="bicg"else 24)
        last=x;x=xx
        norm.append(n0[0])
        if j%k==k-1:
            path.append(torch.cat([x,x[:1]*0],0)[z["pos"]].T)
    return torch.stack(path,1),torch.stack(norm).double().mean(0)


def star(home,k,z,ref,c,law,scale):
    # Full-mesh consistency defect of quadratic monomials, predicted
    # analytically at sensing sites without knowledge of a true state.
    import scipy.sparse.linalg as sl
    xy=g.coords(home,k)
    S,M,inside,edge,tri=g.mesh(xy,k)
    take=np.concatenate(g.select(xy,k))
    X,Y=xy.T
    h=np.array([X*X,X*Y,Y*Y]).T
    w=sl.spsolve(M[inside][:,inside],S[inside]@h)
    zz=np.zeros_like(h)
    zz[inside]=w+[2.,0.,2.]
    G=c.new_tensor(zz[take])
    quant=c.new_tensor(abs(np.spacing(xy.astype(np.float32)))[take])
    m=torch.arange(1,25,device=c.device,dtype=D)
    u,v=torch.meshgrid(m[:12],m[:12],indexing="ij")
    U=np.pi*torch.cat([u.flatten(),m])
    V=np.pi*torch.cat([v.flatten(),m])
    L=U.square()+V.square()
    rate=scale[:,None,None]
    time=torch.arange(1.,18.,device=c.device,dtype=D)[None,:,None]
    K=(time*rate*L.sqrt()).cos()if law else (-time*rate*L).exp()
    xy0=c.new_tensor(xy[take])
    ax=xy0[:,0:1]*U[None]
    ay=xy0[:,1:]*V[None]
    B=ax.sin()*ay.sin()
    cs=ax.cos()*ay.cos()
    def lift(f):return (c[:,None]*K)@f.T
    H1=lift(-B*U.square())
    H2=lift(cs*(U*V))
    H3=lift(-B*V.square())
    G1=lift(ax.cos()*ay.sin()*U)
    G2=lift(ax.sin()*ay.cos()*V)
    defect=torch.stack([G[:,0]*H1*.5,G[:,1]*H2,G[:,2]*H3*.5,G1*quant[:,0],G2*quant[:,1]],-1)
    return defect

def fit(k,z,h,q,base,defects):
    dist=p.wall(k,z["sites"])
    inner=dist[:388]>=dist[:388].quantile(.68)
    mask=torch.arange(388,device=h.device)%3!=1
    train=inner&mask
    val=inner&~mask
    m=dist[388:421]
    late=m>=m[m>1.e-6].quantile(.55)
    vol=torch.cat([base[...,None],defects],-1)
    H,P,Y=t.t.sample(vol)
    x=h[:,36:].reshape(-1,10,388)[:,1:]-H[...,0]
    u=H[...,1:]
    A=u[:,:6,train].diff(dim=1).flatten(1,2)
    y=x[:,:6,train].diff(dim=1).flatten(1)
    L=A.norm(dim=1).clamp_min(1.e-23)
    w,S=t.t.head(A/L[:,None],y,y[:,0]*0.+.001)
    w=w/L
    def predict(f):return (f@w[:,None,:,None]).squeeze(-1)
    def norm(x):return x.norm(dim=-1).clamp_min(1.e-21)
    def metric(f,g):
        ang=(f*g).sum(-1)/norm(f)/norm(g)
        return norm(g-f)/norm(g),ang,norm(f)/norm(g)
    gh=metric((A@w[:,:,None]).squeeze(-1),y)
    growth=u[:,5:,val].diff(dim=1)
    yy=x[:,5:,val].diff(dim=1)
    fitted=predict(growth)
    hold=metric(fitted.flatten(1),yy.flatten(1))
    root=(yy.square().mean((1,2),True)).clamp_min(1.e-22)
    power=(growth.square().sum(-1)/L.square().sum(-1)[:,None,None].clamp_min(1.e-30)).sqrt()
    def pearson(x,y):
        return metric(t.t.center(x.flatten(1)),t.t.center(y.flatten(1)))[1]
    corr=pearson(power,yy.abs())
    # The calibration uses a strict history interval and a spatial split.
    # The clock is inferred without the late validation sites.
    j=m>=m[m>1.e-6].quantile(.23)
    select=j&~late
    P0=P[...,0]
    cost=(P0[:,None,:,42:]-q[:,:,None,42:])[...,select].norm(dim=-1)
    age=cost.argmin(2)
    pk=t.t.unroll(P,age)
    s=pk[...,42:,:]-pk[...,9:42,:]
    xx=(q[...,42:]-q[...,9:42])[...,late]
    actual=t.t.center(xx)
    delta=t.t.center(predict(s[...,late,1:]))
    start=t.t.center(s[...,late,0])
    gain=metric(delta,actual-start)
    direct=start+delta
    raw=norm(xx-s[...,late,0]-predict(s[...,late,1:]))/norm(xx)
    # Score all late sites additionally at an inferred clock that sees
    # the full packet. This second value is a diagnostic of conditional fit.
    clk=t.l.estimate(q,P0,m,m>1.e-6).argmin(2)
    selected=t.t.unroll(P,clk)
    dx=selected[...,42:,:]-selected[...,9:42,:]
    est=t.t.center(dx[...,late,0]+predict(dx[...,late,1:]))
    shape=norm(est-actual)/norm(actual)
    prop=norm(direct-actual)/norm(actual)
    v=(gh[0],hold[0],hold[1],gain[0],gain[1],raw,shape,prop,corr,hold[2],gain[2],w[:,0],(age+13==age.new_tensor([13,14])).double())
    return torch.stack([x[:,None].expand(-1,2)if x.ndim==1 else x for x in v],2)


@torch.no_grad()
def run(root,home,i):
    k,kind=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    h,q,ref,c,info,raw=e.read(home,i%2)
    aux=b.data(home,i%2,("aux",))[0]
    u=torch.arange(128,224,device=c.device)
    h=h[u];q=q[u];c=c[u]
    law=int(info[u[0],9])
    assert (info[u,9]==law).all()
    rule="step5"if law else "step2"
    ctx=aux[u,p.RULES.index(rule)*4+3,0]
    rate=r.rounded(ctx[:,0])
    assert (rate==rate[0]).all()and (ctx[:,2]==0).all()
    source=c@ref["coeff"].T+ctx[:,3:4]*(c@ref["edge"].T)
    start=a.m.tick()
    base=p.forward(ref,source,law,rate,ctx[:,2],rule,torch.arange(2.,19.,device=h.device,dtype=D),slice(None))
    z=r.setup(home,k,kind)
    rows=[]
    def record(tag,X,iterations):
        val=fit(k,z,h,q,base,X)
        assert val.isfinite().all()
        obj=val.flatten(0,1)
        fields=obj.median(0).values.cpu().tolist()
        rows.append(dict(panel=k,kind=kind,tag=str(tag),iterations=float(iterations),seconds=a.m.tick()-start,
                  pass20=float((obj[:,1]**2<.8).double().mean()),**dict(zip(FIELDS,fields))))
        print(k,kind,tag,round(fields[1],6),round(fields[6],7),round(a.m.tick()-start,2),flush=True)
    if kind=="star":
        U=star(home,k,z,ref,c,law,rate)
        record("Hessian",U[...,:3],0)
        record("Quantum",U[...,3:],0)
        record("Joint",U,0)
    else:
        st=[]
        for tol in TOLS:
            V,num=simulate(z,c,law,float(rate[0]),kind,tol,ctx[:,3])
            st.append((V-base)[...,None])
            record(tol,st[-1],num.mean())
        record("Joint",torch.cat(st,3),0)
    ar.put(root/f"{i}.json",dict(source=b.SOURCE,rows=rows,seconds=a.m.tick()-start))
    print("end",i,flush=True)


def seal(root,home):
    records=[ar.get(root/f"{i}.json")for i in range(8)]
    table(root/"audit.csv",[r for v in records for r in v["rows"]])
    for z in records:
        rows=z["rows"]
        x=min(rows,key=lambda v:v["future"])
        print(x["panel"],x["kind"],x["tag"],*(round(x[j],8)for j in ("early","future","align","shape","pass20","angle")),
              "bestShape",min(rows,key=lambda v:v["shape"])["tag"],min(r["shape"]for r in rows))
    archive(home,root,["audit.csv"],"pack321_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
