"""Directional recovery at multiple scales under uncertain transfer.

The four projections can change sign independently. Fit a directional
displacement jointly under spatial RMS risk. A neighborhood contains
simulation outcomes of a fixed, independently fitted rule. The local
adversary is allowed to break the transfer of these outcomes. Its
worst possible loss relative to zero is exactly the spatial norm of
the displacement. There is no target outcome in the optimization.
"""
import torch
from . import trust,risk
from resolve31 import potential as P


def scales(p):
    a=p.unflatten(-1,(4,4))
    m=a.mean((1,2),True)
    x=a.mean(2,True)
    y=a.mean(1,True)
    return torch.stack([m.expand_as(a),(x-m).expand_as(a),
                        (y-m).expand_as(a),a-x-y+m],1).flatten(2)


def table(ctx,p,stats,y):
    k,d=trust.describe(ctx,p,stats)
    b=scales(p/d)
    mag=risk.rms(b).squeeze(-1)
    share=mag/risk.rms(p/d)
    hx,cat,arr,(f,u)=ctx
    extra=torch.cat([.52*share,.41*mag.asinh(),.40*f[:,16:20],
          .32*f[:,22:26],.43*cat[3][:,0:2],.18*cat[3][:,4:6],
          .64*risk.corr(hx[10],hx[11]),.29*hx[13][:,4:6]],1)
    k=torch.cat((k,.59*extra.clamp(-4.,4.)),1)
    # The spatial Gram of the proposed displacements is diagonal.
    # Retain the signed alignment of each with the outcome.
    z=y.double()/d[:len(y)]
    proj=(b[:len(y)]*z[:,None]).mean(2)
    v=torch.cat([z.square().mean(1,True),mag[:len(y)].square(),proj],1)
    return k,b,d,v


def evaluate(v,a):
    yy=v[:,:,0]
    xx,xy=v[:,:,1:].chunk(2,-1)
    g=(xx*a[:,None].square()).sum(-1).clamp_min(0.)
    e=(yy+g-2.*(xy*a[:,None]).sum(-1)).clamp_min(0.)
    return yy.sqrt()-e.sqrt(),g,e


def solve(v,w,eps,steps=9,negative=.45,smooth=.007):
    xx,xy=v[:,:,1:].chunk(2,-1)
    alpha=eps/(1.-eps)
    a=v.new_ones(len(v),xx.size(2))*.5
    for i in range(steps):
        _,g,e=evaluate(v,a)
        h=w*torch.rsqrt(e+smooth**2)
        u=w*torch.rsqrt(g+smooth**2)*alpha
        num=(h[:,:,None]*xy).sum(1)
        den=((h+u)[:,:,None]*xx).sum(1)+.00075
        a=(num/den).clamp(-negative,1.60)
    gain,g,e=evaluate(v,a)
    cost=g.sqrt()
    criterion=(w*((1.-eps)*gain-eps*cost)).sum(1,True)
    # Test the exact, unsmoothed improvement relative to the origin.
    keep=criterion>0.
    a=torch.where(keep,a,torch.zeros_like(a))
    hit=(w*(gain>0.)).sum(1,True)*keep
    return a,torch.cat([hit,(w*gain).sum(1,True)*keep,
                        (w*cost).sum(1,True)*keep,criterion.clamp_min(0.),eps],1)


def predict(ctx,p,stats,y,styles=("Margin",),top=144):
    n=len(y)
    k,b,d,v=table(ctx,p,stats,y)
    data=[]
    # Difference between the recovered displacement and independent
    # physical predictions in coordinates with the same physical units.
    # Use only exterior variables. Measure whether the propagated
    # direction is shared at several scales.
    hx,cat,arr,(f,u)=ctx
    hints=(hx[6][:,38:54],hx[10],hx[11],cat[0],cat[2],arr[0],hx[15][:,16:32])
    matches=torch.cat([risk.corr(p,h.double())for h in hints],1)
    positive=matches.clamp_min(0.).square().mean(1,True)
    stable=(1.-positive).clamp(0.,1.)
    # Ambiguity for temporally slow exterior histories.
    uncertainty=(1.-stats[:,2:3].double().clamp(0.,.5)*2.).clamp(0.,1.)
    phase=(1.-f[:,2:3])*.5
    seen=0
    for z in k[n:].split(416):
        use=slice(n+seen,n+seen+len(z))
        seen+=len(z)
        w,i,near=P.nearest(z,k[:n],top,.73)
        r=w.square().sum(1,True).sqrt()
        eps=(.052+.08*r+.018*near).clamp_max(.48)
        q=[]
        for tag in styles:
            neg=0. if tag=="Unsigned"else .45
            if tag=="Doubt":a=(.03+.22*uncertainty[use]**2+.02*near).clamp_max(.48)
            elif tag=="Burden":a=(.035+.26*stable[use]*uncertainty[use]+.018*near).clamp_max(.48)
            elif tag=="Discord":a=(.018+.25*(1.-phase[use])*stable[use]+.014*near).clamp_max(.48)
            elif tag=="Cautious":a=(.022+.55*stable[use].square()*uncertainty[use]+.018*near).clamp_max(.49)
            elif tag=="Evidence":a=(.012+.78*uncertainty[use]**3+.012*near).clamp_max(.49)
            elif tag=="Open":a=eps*0.
            elif tag=="Hard":a=(.12+.032*near).clamp_max(.49)
            elif tag=="Light":a=eps*.46
            elif tag=="Strict":a=eps.clamp_min(.18)
            else:a=eps
            coeff,info=solve(v[i],w,a,negative=neg)
            q.append(torch.cat((coeff,info),1))
        data.append(torch.stack(q,0))
    u=torch.cat(data,1)
    return (u[:,:,:4,None]*b[None,n:]).sum(2)*d[n:],u


def check():
    torch.manual_seed(362471)
    torch.set_num_threads(1)
    p=torch.randn(53,16,dtype=torch.double)
    b=scales(p)
    torch.testing.assert_close(b.sum(1),p)
    torch.testing.assert_close((b.square().mean(-1)).sum(1),p.square().mean(-1))
    for factor in (1.,-.25,0.):
        target=factor*p
        x=torch.cat([target.square().mean(1,True),b.square().mean(-1),(b*target[:,None]).mean(-1)],1)
        v=x[None].expand(4,-1,-1)
        w=p.new_ones(4,len(p))/len(p)
        ep=p.new_ones(4,1)*.03
        a,diag=solve(v,w,ep,steps=20)
        torch.testing.assert_close(a,p.new_full(a.shape,factor),rtol=.0,atol=.002)
        gain,g,e=evaluate(v,a)
        out=(a[:,None,:,None]*b).sum(2)
        torch.testing.assert_close(e,(out-target).square().mean(-1))
        assert diag[:,3].min()>=0.
    print("margin tests pass")
