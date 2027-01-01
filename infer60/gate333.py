"""H333. Accept a transfer only if signed improvement persists with distance.

This step uses two frozen banks with matching rows and methods. One bank
contains predictions and the other contains exclusively exterior errors.
Allow the same decision effort for all candidate selectors.
"""
from pathlib import Path
import sys,torch,numpy as np
from . import rings332 as a
from .registry import ar,save,table
from .report69 import archive
r=a.r
STAGE="gate333a"
SOURCE="96217c14ee9f6d698f27d3ffd3dcfd1c28bde9b498b7c1969a7e8cc25b853816"
BASIS="c8e663910eacf63af9c58836e15da8b8578738c0f6a782e7bbc2c96cf250a07c"
JOBS=a.JOBS
CAND=("Unit","Nuisance","Stable","Adversarial","Consensus","Shared","Late","Auto","Mixed","Sine","Rounded","Hindcast","Law","Choice","Full","Structural","Coupled","Smooth","Kernel")
RULES=("Profile","SelectDeep","SelectMix","SelectAverage","Soft","LateOnly","Joint","NoGuard",
       "Minimax","Regret","Coherent","Pullback","FixQuarter","AcceptBest","Calm","Confident",
       "Signal","Covariance","Average","Loose","Epsilon","Protected","Plain","Mean","NoDeep","MixGain",
       "Risk","Deep","Transfer","Consistent","Stable","CovFixed")
MODES=RULES
FIELDS=("moved","change","step","loss","bound","adequate","both","support","deep","trough","conditional")
N=1500


def load(home,i):
    def inputs(job,key):
        root=home/job
        assert ar.stamp(root/"sealed.json")==key
        doc=ar.get(root/"sealed.json")
        assert doc["modes"]==list(r.MODES)
        out=ar.load(root/f"{i}.npz",doc["files"][str(i)])
        return {k:torch.as_tensor(z,device="cuda")for k,z in out.items()}
    Z=inputs(r.STAGE,BASIS)
    V=inputs(a.STAGE,SOURCE)
    assert torch.equal(Z["choice"],V["choice"])
    assert torch.equal(Z["clock"][:,:,0],V["clock"][:,:,0])
    return Z["pred"],Z["metrics"],Z["clock"],V["metrics"],V["clock"]


def decide(P,m,c,X,Q):
    # X: case, query, exterior mask, readout, statistics. The reference
    # and every proposed step use the same four target-specific refits.
    cols=[r.MODES.index(v)for v in CAND]
    j0=r.MODES.index("Profile")
    anchor=P[:,:,j0]
    delta=P[:,:,cols]-anchor[:,:,None]
    ctx=X[:,:,:,j0]
    tests=X[:,:,:,cols]
    first=ctx[...,0:1].clamp_min(1.e-16)
    raw0=ctx[...,1:2].clamp_min(1.e-16)
    perfect=tests[...,0]/first
    raw=tests[...,1]/raw0
    movement=tests[...,6]/first
    relative=.7*perfect+.3*raw
    # Under a target-ratio lower bound on directional alignment, 2tL-t^2
    # bounds the improvement per squared unit of proposed change.
    v2=movement.square()
    val=.5*(1.+(1.-perfect.square())/v2.clamp_min(1.e-15))
    val=torch.where(v2>1.e-12,val,0.)
    evidence=1.-relative.square()
    # deep and mid are disjoint. front overlaps deep. Account for this
    # nesting using a stability minimum, never as additional replicates.
    exact=(Q==c[:,:,1:2])
    outer,level,inter,front=relative.unbind(2)
    one=relative.mean(2)
    energy=(.50*outer+.22*level+.28*front)
    worst=torch.maximum(torch.maximum(outer,level),front)
    strength=(1.-worst.square()).clamp_min(0.)
    lower=torch.minimum(val[:,:,0],val[:,:,1])
    all3=torch.minimum(lower,val[:,:,3])
    nominated=all3.clamp(0.,1.)
    stable=exact[:,:,[0,1,3]].all(2,True)
    eligible=(worst<.98)&stable
    steps=(all3-.10).clamp(0.,1.)*eligible
    good=(lower-.10).clamp(0.,1.)*(torch.maximum(outer,level)<.98)*exact[:,:,:2].all(2,True)
    improvement=steps*(2.*(all3-.10)-steps)
    earn=improvement*strength
    # Reference-normalized rewards avoid favoring huge unstable moves
    # on tiny-validation-norm requests.
    step1=(2.*steps*(all3-.10)-steps.square()).clamp_min(0.)
    total=delta.square().sum(-1)
    cen=(delta-delta.mean(-1,True)).square().sum(-1)
    benefit=step1*cen
    median=relative.median(2).values
    # A bounded robust decision which uses no hidden response value.
    dead=first.new_zeros((*first.shape[:2],len(cols)))
    eye=torch.eye(len(cols),device=P.device,dtype=P.dtype)
    hot=lambda a:eye[a.argmin(-1)]
    soft=lambda a:torch.softmax(-14.*a,-1)
    unit=lambda tag:eye[CAND.index(tag)][None,None].expand_as(dead)
    choose=hot(-earn)*steps
    score=hot(-strength)*steps
    profile=hot(energy)
    cert=hot(-benefit)*steps
    noise=torch.minimum((.5*(1.-outer)).clamp_min(0.),strength)
    focus=hot(worst)
    mild=soft(worst)*steps
    id1=unit("Unit")
    safe=unit("Shared")
    middle=unit("Adversarial")
    keep=hot(-good*(1.-energy))*good
    alt=(all3-.25).clamp(0.,1.)*(worst<.9)*stable
    perturb=hot(-alt*strength)*alt
    steps3=(val[:,:,0]-.1).clamp(0.,1.)*(outer<.98)
    cold=(all3-.1).clamp(0.,1.)*(worst<.999)*stable
    alpha=torch.stack([dead,hot(outer),hot(inter),hot(one),soft(energy),safe,profile,focus,
          score,cert,keep,choose,choose*.25,focus*eligible,perturb,cert*(worst<.8),
          middle*steps,id1*steps,mild,hot(-cold*strength)*cold,score*(worst<.92),choose*(raw.amax(2)<1.),
          nominated*focus,hot(median),hot(.5*inter+.5*level),hot(inter)*steps,
          hot(-noise)*steps,hot(outer)*steps3,safe*steps,
          hot(-strength)*steps*(lower>.7),unit("Stable")*steps,id1],2)
    assert alpha.shape[2]==len(MODES)
    result=anchor[:,:,None]+alpha@delta
    charge=alpha.sum(-1)
    sq=(result-anchor[:,:,None]).square().sum(-1)
    target=(delta-delta.mean(-1,True))
    deltaY=alpha@target
    cert0=(2.*alpha*(all3[:,:,None]-.10)*cen[:,:,None]).sum(-1)-deltaY.square().sum(-1)
    assert (cert0[:,:,11]>=-1.e-15).all()
    ref=anchor.norm(dim=-1,keepdim=True).clamp_min(1.e-17)
    frac=sq.sqrt()/ref
    avg=(alpha@worst[...,None]).squeeze(-1)+1.-charge
    ok=(eligible).double().mean(2,True)
    weak=(alpha@all3[...,None]).squeeze(-1)
    interval=(alpha@outer[...,None]).squeeze(-1)+1.-charge
    support=(alpha>1.e-12).double().sum(-1)
    vals=((frac>1.e-10).double(),frac,charge,avg,cert0,stable.double(),ok,support,interval,weak,deltaY.square().sum(-1))
    return result,torch.stack([w.expand_as(charge)for w in vals],3),alpha


@torch.no_grad()
def run(root,home,i):
    k,version=JOBS[i]
    torch.backends.cuda.matmul.allow_tf32=False
    args=load(home,i)
    start=a.a.m.tick()
    pr,score,alpha=decide(*args)
    assert all(v.isfinite().all()for v in (pr,score,alpha))
    # Running the paired decision with reversed records and query order
    # must preserve both choices and the output.
    flip=[v.flip([0,1])for v in args]
    y,st,al=decide(*flip)
    torch.testing.assert_close(pr,y.flip([0,1]))
    torch.testing.assert_close(alpha,al.flip([0,1]))
    seconds=a.a.m.tick()-start
    f=root/f"{i}.npz"
    sha=save(f,pred=pr.cpu().numpy(),metrics=score.cpu().numpy(),alpha=alpha.cpu().numpy())
    rows=[]
    for j,mode in enumerate(MODES):
        obj=score[:,:,j].mean((0,1)).tolist()
        rows.append(dict(domain=k,version=version,mode=mode,**dict(zip(FIELDS,obj))))
    rates=alpha[:,:,11].mean((0,1)).tolist()
    choices=[dict(domain=k,version=version,mode=q,weight=z)for q,z in zip(CAND,rates)]
    ar.put(f.with_suffix(".json"),dict(rows=rows,decisions=choices,seconds=seconds,sha=sha,source=SOURCE,prior=BASIS))
    print(k,version,rows[11],flush=True)
    print("end",i,flush=True)


def seal(root,home):
    files={};rows=[];times=[];choices=[]
    for i in range(8):
        f=root/f"{i}.npz"
        meta=ar.get(f.with_suffix(".json"))
        assert meta["sha"]==ar.stamp(f)and meta["source"]==SOURCE and meta["prior"]==BASIS
        files[str(i)]=meta["sha"]
        rows+=meta.pop("rows");choices+=meta.pop("decisions")
        times.append(meta)
    table(root/"report.csv",rows)
    table(root/"times.csv",times)
    table(root/"choices.csv",choices)
    ar.put(root/"sealed.json",dict(prior=BASIS,files=files,source=SOURCE,modes=MODES,metrics=FIELDS,versions=r.t.HYPOS))
    for row in rows:
        if row["mode"]=="Pullback":print(row["domain"],row["version"],row["moved"],row["step"],row["bound"])
    print("locked",ar.stamp(root/"sealed.json"))
    archive(home,root,["sealed.json","report.csv","times.csv","choices.csv"],"pack333_")


if __name__=="__main__":
    name,path,i=sys.argv[1:]
    assert name==STAGE
    if i=="summary":seal(Path(name),Path(path))
    else:run(Path(name),Path(path),int(i))
