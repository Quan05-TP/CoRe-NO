"""Profile-conditioned perturbations with legal training and inference paths.

A direction is admissible if it depends on the current observation only.
Fit corrections to out-of-fit actions. Fit confidence for the original,
fixed action without using corrected, in-fit residuals.
"""
from pathlib import Path
import time,sys,json
import numpy as np
from . import frames as F, thermobank as T
G,R,E,S,J,L,C,B = F.G,F.R,F.E,F.S,F.J,F.L,F.C,F.B

# Each row is a complete estimator, not an additional observation.
PAIR = [
    ("Simple", "Linear","Direct"),("Single","First","Profile"),
    ("Search","MinError","Orbit"),("Inverse","Inverse","PathMean"),
    ("Recovery","Pair","Drop"),("Mixed","Half","Couple"),
    ("Regrid","Replay","Fixed"),("Strong","Refit","Uniform"),
    ("Weighted","Weighted","Equal"),("Winner","Best","Anchor"),
    ("Control8","Kernel8","Independent"),("Control20","Kernel20","Standing"),
    ("Control80","Kernel80","Incoming"),("Anchor","Anchor","Outgoing"),
    ("Stack","Stack","Symmetric"),("All","All","Scrambled"),
    ("Spatial","Spatial","Backward"),("Response","Response","Modes"),
    ("Transport","Transport","Features"),("Merged","Merged","Kinetic"),
    ("Center","Resolved","Pool"),("Wrong","Wrong","Permuted"),
    ("Total","Total","Directed"),("NoPhase","NoPhase","Reflected"),
    ("NoDelay","NoDelay","Steps"),("Terminal","Terminal","PilotOnly")]
PROPOSE = ("End","Travel","Reversed","Middle","Local","Change","Direct")
CONF = ("Rate","Energy","Defect","Disagree","Static","Evolve","Relation")
SHARED = ("Agreement","Projection","Dynamic","Break","Shortcut")
STRATEGIES = tuple(a[0]for a in PAIR)+PROPOSE+("Separate","Common","Opposite","Trust",
                       "AKRmix","Regime","ScaleMap","NoScale","Stacked","PureAlign")
TESTS = CONF+tuple(a+b for b in SHARED for a in ("Self","Joint","Other"))+("Analog",)
GROUPS = J.GROUPS


def rbf(z,r,alpha):
    u = (np.mean(z*z,1)[:,None]+np.mean(r*r,1)[None]-2*z@r.T/z.shape[1]).clip(0.)
    return np.exp(-u*alpha)


def train_local(p,h,y):
    # A local attention comparator. Match endpoints using energy, agreement
    # and transition summaries. Kernel centers need no prediction labels.
    z = J.stats(p,h,"Static").reshape(len(h),-1)
    z,d = L.normalize(z)
    ref = z[np.linspace(0,len(h)-1,min(96,len(h))).round().astype(int)]
    m = np.concatenate([rbf(z,ref,t)for t in (.4,2.)],1)
    q = (h[...,None]*m[:,None]).astype(float)
    w = L.weighted(h,q,y,.003,relative=.5)
    lab = J.labels(y,h)
    def train():
        # A multi-scale kernel logistic model uses all five events.
        z1,t = L.normalize(m)
        return t,np.stack([J.logistic(z1,b,.32)for b in lab.T],1)
    return d,ref,w,train()


def local(p,h,model):
    d,ref,w,(stats,v) = model
    u = J.stats(p,h,"Static").reshape(len(h),-1)
    z = L.normalize(u,d)[0]
    m = np.concatenate([rbf(z,ref,t)for t in (.4,2.)],1)
    return h*(1.+m@w)[:,None],J.sigmoid(v[0]+L.normalize(m,stats)[0]@v[1:])


def group_setup(p,d,system,stats=None):
    # Additional domain-specific response correction on all forecasts.
    h = F.anchor(d,system)
    raw = np.stack([d[row[1+system]]for row in PAIR],-1)
    u,c = L.normalize(J.stats(p,h,"Static")[:,0],stats)
    g = h[...,None]*u[:,None]
    fields = L.scales(raw.swapaxes(-1,-2)).swapaxes(1,3).copy()
    return h,dict(Regime=g,Stacked=raw,NoScale=np.concatenate([g,raw],-1),
                  ScaleMap=np.concatenate([g,fields.reshape(len(h),16,-1)],-1)),c


def fit(plans):
    # Source cal draws were not used for simulation base fitting.
    st = time.process_time()
    groups = []
    actions = [F.data(a,i)for i,a in enumerate(plans)]
    raw = [dict()for _ in actions]
    labels = []
    for j,(p,d,y) in enumerate(plans):
        h,q,t = group_setup(p,d,j)
        z = y[:,C]
        extra = {k:L.weighted(h,v,z,.004,relative=.5)for k,v in q.items()}
        bst = train_local(p,h,z)
        labs = J.labels(z,h)
        labels.append(labs)
        conf = {a:J.fit(p,h,z,a)for a in CONF}
        for a in SHARED:
            raw[j][a] = E.features(p,h,a)
        groups.append(dict(t=t,extra=extra,local=bst,base=conf))
    # Use equal numbers from each generator for the shared external
    # calibration. Use all rows in each separate and transfer control.
    n = min(map(len,labels))
    ix = [np.linspace(0,len(x)-1,n).round().astype(int)for x in labels]
    pooled = np.concatenate([a[s]for a,s in zip(labels,ix)])
    priors = {}
    for a in SHARED:
        xs = [u[a]for u in raw]
        joint = E.fit(np.concatenate([x[s]for x,s in zip(xs,ix)]),pooled,shared=True)
        priors[a] = joint,[E.fit(u,y,shared=True)for u,y in zip(xs,labels)]
    theta = {}
    for m in PROPOSE:
        theta[m] = F.train(actions,m,.008,share=6.)
    theta["Separate"] = F.train(actions,"End",.008,share=1.)
    theta["Common"] = F.train(actions,"End",.008,share=1.e5)
    return dict(models=groups,conf=priors,theta=theta,seconds=time.process_time()-st)


def read(bundle,p,d,system,mode):
    point = {k:d[k0[system]]for k,*k0 in PAIR}
    u = bundle["models"][system]
    h,q,_ = group_setup(p,d,system,u["t"])
    for a,v in u["extra"].items():
        point[a] = h+q[a]@v
    tests = {a:J.predict(j,p,h)for a,j in u["base"].items()}
    point["AKRmix"],tests["Analog"] = local(p,h,u["local"])
    for a,(pool,models)in bundle["conf"].items():
        x = E.features(p,h,a)
        for method,k in [("Self",models[system]),("Joint",pool),("Other",models[1-system])]:
            tests[method+a] = E.predict(k,x)
    for arm in PROPOSE:
        point[arm] = F.apply(p,h,arm,bundle["theta"][arm][system])
    w = bundle["theta"]
    for arm,k in [("Separate",w["Separate"][system]),("Common",w["Common"][system]),
                  ("Opposite",w["Separate"][1-system])]:
        point[arm] = F.apply(p,h,"End",k)
    # Scale allocation avoids moving high-confidence directions far and
    # avoids large norms when a sector has negligible evidence.
    b = "Projection" if mode==B.MODES[0]else "Agreement"
    prob = tests["Joint"+b][:,1:][...,None]
    x = L.scales(point["End"]-h)
    point["Trust"] = h+((1.-prob)*x).sum(1)
    point["PureAlign"] = (L.scales(h)*(2.*prob).clip(0.,1.)).sum(1)
    if set(point)!=set(STRATEGIES)or set(tests)!=set(TESTS):
        raise ValueError("measurements")
    return point,tests


def packets(root,mode,index):
    d = root/"comparators"/mode
    return [G.load(q/"cal.npz")[0]for q in (d,d/("heat"+str(index)))]


def demo(root,index):
    for mode in B.MODES:
        fitvals,check = F.packets(root,mode,index)
        bucket = fit(fitvals)
        print(mode,"cost",bucket["seconds"],flush=True)
        for i,(p,d,y)in enumerate(check):
            st = time.process_time()
            pts,tests = read(bucket,p,d,i,mode)
            h = pts["Center"]
            truth = y[:,C]
            print(mode,i,"n",len(truth),"read",time.process_time()-st,flush=True)
            for k in ("Center",*STRATEGIES[len(PAIR):]):
                print(mode,i,k,round(B.status(truth,pts[k])["gain"],5),flush=True)
            t = J.labels(truth,h)
            for k,forecast in tests.items():
                v = np.array([J.measure(z,pred)for z,pred in zip(t.T,forecast.T)])
                print(mode,i,k,*np.round([*v[0,2:4],*v[1:,2:4].mean(0)],5),flush=True)


if __name__=="__main__":
    demo(Path(sys.argv[1]),int(sys.argv[2]))
