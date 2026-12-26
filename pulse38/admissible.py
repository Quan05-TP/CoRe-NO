"""Choose a signed action that survives competing exterior mechanisms.

For source case i store the signed alignment of the true change with
four orthogonal bands of the candidate forecast. Repeatedly tilt weights
toward nearby source rows with low gains. The loss is the spatial
RMS (not its square). The final check is a computable log moment bound
on the unsmoothed conditional risk under a KL shift of the source law.
"""
import torch
from frontier36 import margin,risk
from resolve31 import potential as P


def price(g,w,eta,rho):
    a=(w.clamp_min(1.e-180).log()-g/eta)
    return -eta*(a.logsumexp(1,True)+rho),a.softmax(1)


def lower(g,w,rho,units):
    # Include several positive temperatures. Taking the maximum is
    # still a lower bound for a fixed decision and ambiguity radius.
    eta=units[:,None,:]*units.new_tensor((.16,.33,.65,1.,2.,4.,9.))[None,:,None]
    logz=(w[:,None,:].clamp_min(1.e-180).log()-g[:,None,:]/eta).logsumexp(2,True)
    return (-eta*(logz+rho[:,None,:])).amax(1)


def choose(v,w,rho,steps=10,negative=.60,smooth=.012,style="Safe"):
    # Each simulation row has a fixed joint outcome. Reweight the
    # full discrete joint law, without moving its individual labels.
    yy=v[:,:,0]
    xx,xy=v[:,:,1:].chunk(2,-1)
    step=w.new_ones(len(w),4)
    # Scale the entropic temperature by the typical unit move, avoiding
    # smaller / larger latent scale imposing a stricter / weaker test.
    unit=(w*xx.sum(-1).sqrt()).sum(1,True).clamp_min(.015)
    eps=.001
    zero=torch.zeros_like(step)
    candidates=[zero,step]
    a=.5*step
    for i in range(steps):
        g,h,e=margin.evaluate(v,a)
        if style=="Average":z=w
        else:
            _,z=price(g,w,unit*(.72+.04*i),rho)
            z=.21*w+.79*z
        t=(z*(e+smooth**2).rsqrt())[:,:,None]
        c=((t*xy).sum(1)+eps*.20)/((t*xx).sum(1)+eps)
        if style=="NoBands":
            c=((t*xy).sum((1,2))+.0008)/((t*xx).sum((1,2))+.004)
            c=c[:,None].expand_as(step)
        c=c.clamp(0. if style=="Positive"else -negative,1.52)
        a=.65*c+.35*a
        if i in (2,steps-1):candidates.append(a)
    candidates.extend([a*.6,a*.27])
    coef=torch.stack(candidates,1)
    h=(xx[:,None]*coef[:,:,None].square()).sum(-1).clamp_min(0.)
    err=(yy[:,None]+h-2.*(xy[:,None]*coef[:,:,None]).sum(-1)).clamp_min(0.)
    diff=yy[:,None].sqrt()-err.sqrt()
    expect=lambda v:(w[:,None]*v).sum(2,True)
    mu=expect(diff)
    def spread(a):return a[:,None].expand_as(mu)
    if style=="Average":lbound=mu
    else:
        lbound=lower(diff.flatten(0,1),w[:,None].expand_as(diff).flatten(0,1),
                     spread(rho).flatten(0,1),spread(unit).flatten(0,1)).view_as(mu)
    table=torch.cat([coef,expect(diff>0.),mu,expect(h.sqrt()),lbound,spread(rho)],2)
    table[:,0,7]=0.
    idx=table[:,:,7].argmax(1)
    return table.gather(1,idx[:,None,None].expand(-1,1,9)).squeeze(1)


def matrix(prediction,truth,scale):
    bands=margin.scales(prediction/scale)
    n=len(truth)
    unit=truth/scale[:n]
    strength=bands.square().mean(2)
    alignment=(bands[:n]*unit[:,None]).mean(2)
    gram=torch.cat([unit.square().mean(1,True),strength[:n],alignment],1)
    return bands,gram


def key(x,p,bench,style="Safe"):
    g=risk.geometry(x.device)
    obs,d=risk.strengths(x.double(),g)
    f=p.double()/d
    m=risk.rms(f)
    pieces=risk.rms(margin.scales(f)).squeeze(2)/m
    # Standardized nonconformity of external reveal and change in
    # forecast are features. Do not treat them as interior accuracy.
    def signature(row):
        mean,early,no,gh,r,h=row
        div=h[:,6:7]/h[:,7:8].clamp_min(.01)
        return torch.cat([.48*h[:,0:4].asinh(),.46*h[:,6:9].asinh(),
            1.12*div.asinh(),h[:,11:12].sqrt(),2.*h[:,12:13],h[:,13:14],
            .5*h[:,14:16],1.1*h[:,16:],.72*risk.corr(f,mean),
            .57*risk.corr(f,no),.50*risk.corr(f,early)],1)
    aux=torch.cat([signature(b)for b in bench],1)
    if style=="NoWitness":aux=aux*0.
    if style=="Sensors":aux=0.*aux;m=m*0.;pieces=pieces*0.
    phi=torch.cat([.79*obs,1.04*obs[:,:3],1.07*obs[:,13:16],.83*aux,
                   1.00*torch.log(.032+m),.96*pieces],1).clamp(-6.,6.)
    unit=d*(.44+.44*m).clamp(.32,3.)
    return phi,unit


def process(features,prediction,target,style="Safe",batch=256,top=144):
    phi,d=features
    n=len(target)
    b,v=matrix(prediction.double(),target.double(),d)
    assert n<len(phi) and n>=top
    rows=[]
    for f in phi[n:].split(batch):
        w,idx,q=P.nearest(f,phi[:n],top,.91)
        # Dimensionless ambiguity radius. No finite target guarantee
        # is claimed for either its choice or the neighborhood.
        rho=(.008+.0084*q+.048*w.square().sum(1,True)).clamp_max(.40)
        if style=="Strict":rho=(.044+1.44*rho).clamp_max(.72)
        if style=="Mild":rho=rho*.32
        if style=="Average":rho=rho*0.
        z=choose(v[idx],w,rho,style=style)
        rows.append(torch.cat([z,q,w.square().sum(1,True).reciprocal()],1))
    out=torch.cat(rows)
    view=(b[n:]*out[:,:4,None]).sum(1)*d[n:]
    assert torch.isfinite(view).all() and torch.isfinite(out).all()
    return view,out


def predict(x,p,y,bench,styles=("Safe",),top=144):
    base=key(x,p,bench)
    out={}
    for style in styles:
        f=key(x,p,bench,style) if style in ("Sensors","NoWitness")else base
        out[style]=process(f,p,y,style,top=top)
    return out


def check():
    torch.manual_seed(380430)
    torch.set_num_threads(1)
    p=torch.randn(84,16,dtype=torch.double)
    n=60
    s=torch.ones(len(p),1,dtype=p.dtype)
    u,_=matrix(p,p[:n],s)
    torch.testing.assert_close(u.sum(1),p)
    for k in (0.,1.,-.31):
        q,z=process((s,s),p,k*p[:n],top=n)
        assert (z[:,7]>=0.).all()
        torch.testing.assert_close(q,k*p[n:],atol=.028,rtol=.003)
    # Dual bound must hold against every admissible discrete law.
    w=torch.rand(72,39,dtype=p.dtype).softmax(1)
    a=torch.randn_like(w).softmax(1)
    rho=(a*(a/w).log()).sum(1,True)
    g=torch.randn_like(w)
    q=lower(g,w,rho,torch.ones_like(rho))
    assert ((a*g).sum(1,True)>=q-1.e-12).all()
    bound,r=price(g,w,s[:len(w)],rho)
    v=(r*(r/w).log()).sum(1,True)
    actual=(r*g).sum(1,True)
    torch.testing.assert_close(price(g,w,s[:len(w)],v)[0],actual)
    print("verified four-band reconstruction, sign, abstention and entropic bounds")
