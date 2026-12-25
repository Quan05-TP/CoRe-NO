"""Frozen intervention and source-side risk comparison.

The policy never consumes a query outcome, panel, identity or another
query. Calibration folds consist only of fresh simulated trajectories.
All network readers, including plain controls, receive the same physics,
risk calibration and supervised data. Standalone numerical competitors
retain their own native predictor. Explicit resource accounting covers
physics contexts, fitting, application and calibration separately.
"""
import time
import numpy as np
import torch
from escape30 import laws as L,unify
from resolve31 import atlas,carrier,coupling,transfer as T,potential as V
from inverse29.stage import joined,subset
from . import stream,risk,catalog,arrival


MODE=risk.MODE


def stamp():
    if torch.cuda.is_available():torch.cuda.synchronize()
    return time.monotonic()


def priors(bank,device,tiny=False):
    # Lists of complete source blocks in order. Use independent starts
    # for physics selection. Model inputs never include source tags.
    mem=stream.memory(bank,device,96 if tiny else 8192)
    motion=atlas.prepare(*mem)
    laws=L.make(MODE,device,samples=(2048,1024)if tiny else (131072,65536))
    guide=carrier.init(MODE,device,768 if tiny else 16384)
    h=arrival.build(768 if tiny else 65536,device)
    return laws,motion,guide,h


def likelihood(cal,labels):
    x,y=cal
    small=catalog.fit(x.double(),y.double(),labels)
    # Coarse strata support H31-derived paired and change-only controls.
    count=int(labels.max())+1
    n=len(labels)//count
    assert count>=10 and n%4==0
    core=risk.geometry(x.device)[3]
    side=coupling.prepare((x,y.index_select(1,core)),(n//4,)*count)
    return small,side


def context(x,prior,memo):
    laws,motion,guide,h=prior
    small,side=memo
    raw=L.context(x,laws)
    space=atlas.collect(x,motion)
    extra=torch.cat((carrier.collect(x,guide),coupling.read(x,side)),1)
    cond=catalog.predict(x.double(),small)
    k=risk.geometry(x.device)
    arrival_rows=joined(arrival.estimate(t,h,.115)for t in x.split(144))
    hidden,back,aux=arrival_rows
    evidence=hidden.index_select(1,k[3]),back.index_select(1,k[3]),aux
    info=risk.strengths(x.double(),k)
    out=(*raw,space,extra),cond,evidence,info
    assert all(torch.isfinite(z).all()for cols in out for z in cols)
    return out


def standalone(ctx):
    parts,cond,evidence,info=ctx
    return dict(Envelope=parts[6][:,38:54],Pulse=parts[3],Edge=parts[10],
                Atlas=parts[15][:,:16],Catalog=cond[0],Motion=cond[2],
                Arrival=evidence[0],ArrivalReverse=evidence[1])


def fields(p,g):
    # No unobserved candidate score or model-specific auxiliary output.
    a=p.index_select(1,g[3]) if p.shape[1]==160 else p
    return a,a[:,None],a[:,None],a[:,:1]*0.


def legacy(cc,p1,truth,xx,p2,style,g,old=False):
    def slots(ctx):return ctx[0][:15]if old else ctx[0]
    a,b=fields(p1,g),fields(p2,g)
    y=truth.index_select(1,g[3])
    if old:
        lib=unify.fit(a,slots(cc),y,style)
        def read(v):
            return unify.transfer(subset(b,v),subset(slots(xx),v),lib,style)[0]
        return torch.cat([read(slice(i,i+384))for i in range(0,len(p2),384)])
    lib=T.fit(a,slots(cc),y,style)
    return T.run(b,slots(xx),lib,style)[0]


def transform(ctx,p,g,style):
    # Actions are local to each sample. A source simulation donates
    # evidence about the effectiveness of a *rule*, never its pixels.
    history,cond,(new,back,aux),base=ctx
    ge,per,cycle,shot,rev,flat,sp,col,rig,sc,edge,lin,lock,flag,signal,at,guide=history
    net=fields(p,g)[0].double()
    scale=ge[:,:1].clamp_min(1.e-20)
    z=lambda u,cap=4.:L.bound(u.double()/scale,scale.new_tensor(cap))
    f=base[0].double()
    rate=ge[:,2:3]
    rapid=((rate-.39)*10.).sigmoid()
    smooth=((.33-rate)*12.).sigmoid()
    r=(8.*(.73-ge[:,3:4])).sigmoid()
    wave=rapid*r
    # Posterior averaging across distinct generators. Disagreement with
    # a complementary physics estimate remains an input at decision time.
    law=cond[0]
    drift=cond[2]
    diag=cond[3]
    mixture=.57*cond[4]+.43*cond[5]
    score=aux.double()
    align=torch.cat([score[:,:1],score[:,2:4],score[:,5:7].square().sum(1,True),
                     score[:,7:9].square().sum(1,True).sqrt().asinh()],1)
    arrival_field=z(back if style=="Reverse"else new,3.6)
    band=z(sp[:,54:70] if style=="Reverse"else sp[:,38:54],8.)
    ray=z(rev if style=="Reverse"else shot,7.)
    macro=z(at[:,16:32],4.)
    mean=z(net,4.)
    slope=(.5*z(edge)+.5*z(lin))
    heat=(.6*z(col)+.4*z(sc[:,3:19]))
    slow=z(drift,2.5)
    tracked=z(law,3.)
    if style=="NoNet":mean=mean*0.
    if style=="NoArrival":arrival_field=0.*arrival_field;align=0.*align
    if style=="NoWave":band=ray=arrival_field=0.*band
    if style=="NoFlow":slope=heat=slow=0.*slope
    if style=="NoCatalog":
        slow=tracked=0.*tracked
        mixture=mixture*0.
        diag=diag*0.
    # On the common square, the constant, the along-strip contrast
    # and the within-row residual are orthogonal under the spatial norm.
    a=mean.reshape(-1,4,4)
    ab=a.mean(1,keepdim=True)
    normal=(ab-a.mean((1,2),True)).expand_as(a).flatten(1)
    across=(a-ab).flatten(1)
    if style=="NoBands":normal=across=normal*0.
    high=band-band.mean(1,True)
    # Explicit resolution-dependent pulse and convection patterns.
    frame=torch.stack([mean,normal,across,macro,band*wave,high*wave,ray*wave,
                       arrival_field*wave,slope*smooth,heat*smooth,
                       tracked,slow*smooth],1)
    if style=="NetOnly":
        frame=frame.clone()
        frame[:,3:]=0.
    strength=(2.4*L.rms(frame).squeeze(2)).asinh()
    concordance=(frame*mean[:,None]).mean(2)/(
        L.rms(frame).squeeze(2)*L.rms(mean)).clamp_min(1.e-18)
    waves=torch.cat([ge[:,2:6],ge[:,7:9],sp[:,:1],sp[:,3:6],
             guide[:,16:19],flag[:,4:6],flag[:,:4].mean(1,True)],1)
    signature=torch.cat([diag[:,:3],diag[:,4:7],diag[:,8:10]],1)
    if style=="NoMeta":mixture=mixture*0.;signature=0.*signature
    if style=="NoAgreement":concordance=concordance*0.
    if style=="NoClock":waves=waves*0.;f=f*0.;align=align*0.
    key=torch.cat([.59*f,.79*waves,1.55*mixture.sqrt(),.48*signature,
                  .63*align*wave,.35*strength,.30*concordance],1).clamp(-6.,6.)
    return key,frame,scale


def library(cc,p1,y,g,style):
    key,frame,scale=transform(cc,p1,g,style)
    unit=(.62+.42*L.rms(frame[:,0])).clamp(.45,4.)
    target=y.index_select(1,g[3]).double()/scale
    table=V.upper(V.gram(frame/unit[:,None],target/unit))
    assert torch.isfinite(table).all() and torch.isfinite(key).all()
    return key,table


def action(ctx,p2,lib,g,style,top=160,temp=.80,penalty=.013,steps=9):
    key,frame,scale=transform(ctx,p2,g,style)
    if style=="Wide":top=448
    if style=="Short":top=48
    if style=="Conservative":penalty*=3.4
    def read(t):
        flat,w,d,c=V.evidence(key[t],lib,"Model",top,temp)
        ridge=penalty*(1.+.018*d+2.5*c)
        value,table=V.solve(flat,w,ridge,frame.shape[1],steps,.014,style=="Square")
        pred=V.mix(frame[t],value)
        # Probability of a smaller error on the conditional source law,
        # not posterior concentration on one source hypothesis.
        estimates=torch.cat([table[:,3:4],table[:,:3],table[:,6:7],d,c,value],1)
        return pred*scale[t],estimates
    return joined(read(slice(i,i+304))for i in range(0,len(p2),304))
