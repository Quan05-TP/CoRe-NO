"""Assess the three clocks of the sensor relative to a fixed signed change."""
import numpy as np
from . import forward as F,runner as U
G=U.G
def auc(win,q):
    # Rank test with ties. If the target is constant the value is undefined.
    n=int(win.sum())
    if n==0 or n==len(win):return -1.
    u,ix,cnt=np.unique(q,return_inverse=True,return_counts=True)
    rank=np.cumsum(cnt)-(cnt-1)*.5
    return (rank[ix[win]].sum()-n*(n+1)*.5)/(n*(len(win)-n))

PANELS={"Archive":("Sound","Center","Boundary"),"Room":("RawRoom",),
        "Plate":("Plate",),"Solar":("Energy","Vertical"),
        "Single":("Single0","Single1"),"Diffuse":("Diffuse0","Diffuse1")}
MULT={"Archive":(4,12,12),"Room":(1,),"Plate":(1,),"Solar":(1,1),"Single":(1,1),"Diffuse":(1,1)}
RATES={"Sound":6144,"Center":3072,"Boundary":3072,"RawRoom":6144,
        "Plate":7776,"Energy":1125,"Vertical":1125,
        "Single0":1188,"Single1":1188,"Diffuse0":1188,"Diffuse1":1188}
PANELS["Stages"]=F.J.PANELS
MULT["Stages"]=(10,10)
for k in F.J.PANELS:RATES[k]=960
PANELS.update(Pressure=("Layer","Gauss"),Porous=("Interior","Wall"))
MULT.update(Pressure=(128,128),Porous=(6,6))
RATES.update(Layer=2048,Gauss=2048,Interior=2304,Wall=2304)
for key,n,rows in (("Inclusion",99,36),("Interface",100,36),("Buoyant",19,288),("LayerDNS",12,288)):
    PANELS[key]=(key,)
    MULT[key]=(n,)
    RATES[key]=n*rows
    assert n*rows==F.HELD[key]
METHODS=F.ALL
METERS=("n","wins","predicted","brier","auc","amplitude","truth","error","dot","p2","y2",
        "opposed","harm","meanSkill","estimated","regret","alignment","angle","aligned","zero")
CUTS=(.1,.25,.5,.75,1.)
KEPT=("count","error","truth","wins","prediction","accepted")
DIRECTION=("rms","dot","p2","aligned","wins")


def rms(v):return np.sqrt(np.square(v).mean(-1))


def analyze(y,u,q):
    # Use floating point independently of field units or sign.
    n=len(y)
    true=rms(y)
    e=rms(u-y)
    prob=1./(1.+np.exp(-q[:,0].clip(-700,700)))
    win=e<true
    dot=(y*u).mean(1)
    h2=(u*u).mean(1)
    a=np.sqrt(h2)
    mixed=np.divide(true-e,true+e,out=np.zeros_like(e),where=true+e>0.)
    harm=(e-true).clip(0.)
    cosine=np.divide(dot,true*a,out=np.zeros_like(e),where=(true*a)>0.)
    row=[n,win.sum(),prob.mean(),np.square(prob-win).mean(),auc(win,prob),
         a.sum(),true.sum(),e.sum(),dot.sum(),h2.sum(),np.square(true).sum(),
         harm[dot<=0.].sum(),harm.sum(),mixed.mean(),*q[:,1:].mean(0),
         cosine.mean(),(dot>0.).sum(),(true==0.).sum()]
    assert len(row)==len(METERS)
    out=[]
    for score in (prob,q[:,1],q[:,1]-.25*q[:,2],q[:,3]):
        order=np.argsort(-score,kind="stable")
        rows=[]
        for frac in CUTS:
            j=order[:max(1,int(np.ceil(frac*n)))]
            rows.append([len(j),e[j].sum(),true[j].sum(),win[j].sum(),prob[j].sum(),
                         (q[j,1]>.25*q[j,2]).sum()])
        out.append(rows)
    return np.array(row),np.array(out)


def force(key,m):
    if key=='Stages':return F.J.group(key,m)
    panel=PANELS[key]
    assert m.shape==(F.COUNTS[key],4)and m.dtype==np.int32
    masks=[m[:,0]==j for j in range(len(panel))]
    assert [int(a.sum())for a in masks]==[RATES[k]for k in panel]
    units=[]
    slices=[]
    descriptions=[]
    labels=[]
    for j,(tag,q) in enumerate(zip(panel,masks)):
        groups=np.unique(m[q,1]) if key in F.HELD or key in ("Archive","Pressure","Porous")else [None]
        assert len(groups)==MULT[key][j]
        if key=="Pressure":assert tuple(groups)==tuple(range(3504,3632))
        if key=="Porous":assert tuple(groups)==(12,13,15,16,17,18)
        if key in F.HELD:
            assert list(groups)==list(range(MULT[key][0]))
            assert set(m[:,2])=={"Interface":{1,3,6},"Inclusion":{1,3,6},
                                 "Buoyant":{1,2,3},"LayerDNS":{1,2}}[key]
            assert set(m[:,3])==({1,5,20} if key=="LayerDNS"else {0,1,2})
        for i in groups:
            w=q if i is None else q&(m[:,1]==i)
            if key=="Porous":assert w.sum()==384
            if key in F.HELD:assert w.sum()==F.HELD[key]//MULT[key][0]
            if key=="Pressure":assert w.sum()==16
            units.append(w)
            labels.append([tag,int(i or 0),int(w.sum())])
        if key in F.HELD or key in ("Archive","Pressure","Porous"):cols=(2,3)
        else:cols=(1,2,3)
        for col in cols:
            for value in np.unique(m[q,col]):
                w=q&(m[:,col]==value)
                slices.append(w)
                descriptions.append([tag,col,int(value),int(w.sum())])
    assert np.stack(units).sum(0).min()==np.stack(units).sum(0).max()==1
    return masks,np.stack(units+slices),dict(groups=labels,strata=descriptions)


BANDS=("mean","gradients","rest")
TERMS=("dot","p2","y2")
def orthogonal():
    q=np.arange(4)
    s=np.cos(np.pi/4*(q[:,None]+.5)*q[None,:])/np.sqrt(2.)
    s[:,0]/=np.sqrt(2.)
    b=np.kron(s,s)
    np.testing.assert_allclose(b.T@b,np.eye(16),atol=2.e-15)
    return b


def breakdown(y,pred,mask):
    # Parseval decomposition of squared change and work, not the primary risk.
    left=pred@orthogonal()
    a=np.stack([left*y[:,None],left**2,np.broadcast_to(y[:,None]**2,left.shape)],axis=-2)
    w=np.eye(3)[[0,1,2,2,1]+[2]*11]/16.
    z=(a@w).reshape(len(left),-1)
    return (mask@z).reshape(len(mask),3,3,3).transpose(1,0,3,2)


def predict_shape(key,j):
    a=(2,8,1,3)
    p=len(PANELS[key])
    return dict(bands=(1,3,len(METHODS),len(j["groups"])+len(j["strata"]),3,3),
           cost=a+(len(METHODS),len(j["groups"])+len(j["strata"])),
           meter=a+(p,len(METERS)),cut=a+(p,4,len(CUTS),len(KEPT)),
           direction=a+(p,len(METHODS),len(DIRECTION)))


class Tabulate:
    def __init__(self,key,m,y):
        self.key=key
        self.masks,self.groups,self.index=force(key,m)
        self.y=y.astype(float)
        self.true=rms(self.y)
        assert all(np.isfinite(self.y).all()and self.true[s].sum()>0. for s in self.masks)
        self.val={k:np.full(v,np.nan)for k,v in predict_shape(key,self.index).items()}
        self.val["bands"].fill(0.)
        self.spectral=self.y@orthogonal()
        self.population=self.groups.astype(float)
        self.starts=np.cumsum((0,)+MULT[key])

    def add(self,p,trace,names,z):
        idx=tuple([slice(None),slice(None),U.LAYOUTS.index(p)]if trace is None
                  else [G.CLOCKS.index(trace[0]),trace[1],U.LAYOUTS.index(p)])
        assert z["pred"].shape==(len(names),len(self.y),3,16)
        for i,name in enumerate(names):
            y=z["pred"][i].astype(float)
            e=rms(y-self.y[:,None])
            w=METHODS.index(name)
            where=idx+(slice(None),w,slice(None))
            assert np.isnan(self.val["cost"][where]).all()
            self.val["cost"][where]=e.T@self.groups.T
            if trace is None or trace[0]=="time":
                b=breakdown(self.spectral,y,self.population)
                self.val["bands"][idx[2],:,w]+=b if trace is None else b/8.
            for j,m in enumerate(self.masks):
                u=y[m]
                dot=(u*self.y[m,None]).mean(2)
                r=rms(u)
                data=np.array([r.sum(0),dot.sum(0),(r*r).sum(0),(dot>0.).sum(0),
                               (e[m]<self.true[m,None]).sum(0)]).T
                self.val["direction"][idx+(slice(None),j,w,slice(None))]=data
                if name!=F.PROPOSAL:continue
                for h in range(3):
                    a,b=analyze(self.y[m],u[:,h],z["confidence"][m,h].astype(float))
                    self.val["meter"][idx+(h,j)]=a
                    self.val["cut"][idx+(h,j)]=b

    def finish(self):
        validate(self.key,self.index,self.val)
        return self.val


def validate(key,index,d):
    for k,v in predict_shape(key,index).items():assert d[k].shape==v and np.isfinite(d[k]).all(),k
    a=d["cost"]
    assert (a>=0.).all()
    starts=np.cumsum((0,)+MULT[key])
    zero=METHODS.index("Hold")
    bands=d["bands"]
    assert (bands[...,1:]>=0.).all()
    np.testing.assert_allclose(bands[...,2],np.broadcast_to(bands[:,:,:1,...,2],bands[...,2].shape),rtol=1.e-8)
    assert not bands[:,:,zero,:,:,:2].any()
    np.testing.assert_allclose(a[...,zero,:],np.broadcast_to(a[0,0,0,0,zero],a[...,zero,:].shape))
    for i,tag in enumerate(PANELS[key]):
        m=d["meter"][...,i,:]
        c=d["cut"][...,i,:,:,:]
        pooled=bands[:,:,:,starts[i]:starts[i+1]].sum(axis=(3,4))
        di=d["direction"][G.CLOCKS.index("time"),:,:,:,i].mean(0)
        np.testing.assert_allclose(di[...,1:3],pooled[...,:2],rtol=1.e-7,
            atol=max(np.abs(pooled).max()*1.e-13,1.e-300))
        np.testing.assert_allclose(m[G.CLOCKS.index("time")].mean(0)[...,10],pooled[:,:,0,2],rtol=1.e-8)
        v=a[...,starts[i]:starts[i+1]].sum(-1)
        np.testing.assert_allclose(v[...,zero],m[...,6],rtol=2.e-10)
        np.testing.assert_allclose(v[...,METHODS.index(F.PROPOSAL)],m[...,7],rtol=2.e-10)
        np.testing.assert_allclose(c[...,-1,1],np.broadcast_to(m[...,7,None],c[...,-1,1].shape))
        assert (m[...,0]==RATES[tag]).all()
        assert (m[...,11]<=m[...,12]+1.e-7).all()
