"""Compare normalized and physical trajectory risks at identical inputs."""
import torch
from ..h15 import operator
from ..h15.source import rms,norm

def annotated(rows):
    out=[]
    for x,y in rows:
        s=norm(x)[1]
        # fit.bundle divides the label array including these tags by s.
        # Expose physical error weights to the loss only, never the forward.
        w=s/rms(y[:,:16]).mean().clamp_min(1.e-8)
        out.append((x,torch.cat([y,s*w],1)))
    return out

def risk(p,y,key):
    q=y[:,:16]
    err=rms(p-q)
    if key=="Physical":return (err*y[:,-1:]).mean()
    if key=="Uniform":return err.mean()
    if key=="Direction":return (err/(.03+rms(q))).mean()
    if key=="Balance":return (err*(y[:,-1:]/(.25+rms(q))).sqrt()).mean()
    if key=="Original":return operator.objective(p,q)
    raise KeyError(key)


def dense_rows(data,npaired):
    out=[]
    for i,(x,y)in enumerate(data["fit"]):
        a=data["aux"].get(i)
        if a is None:a=y.new_zeros(len(y),500)
        if i>=len(data["fit"])-npaired:
            s=norm(x)[1]
            # Include a factor that reverses per-view normalization in
            # a shared, stable unit. The unit uses only exterior scales.
            pair=s.view(-1,2).amax(1,keepdim=True).repeat_interleave(2,dim=0)
            if not torch.equal(x[::2,:8],x[1::2,8:16]):raise ValueError("views")
            tag=s.square()/pair
        else:tag=y.new_zeros(len(y),1)
        out.append((x,torch.cat([y,a,tag],1)))
    return out

def fields(model,z,count):
    if hasattr(model,"field"):
        f=model.field(z)
        return f[:,model.central],f[-count:]
    v,_,f=model.decode(*model.encode(z),count)
    return v,f

def physical_pair(z,f):
    # Multiply predictions in their own units by s_i / max(s_A,s_B).
    return z.view(-1,1,1)*f


def paired(pred,truth,tags,variant="Aligned"):
    """Constrain the same unobserved field advanced by an extra observation.

    The first three overlapping times supply a consistency test, while
    the last change depends on two distinct future increments. Merely
    driving overlap errors to zero would incentivize a zero operator.
    """
    x=physical_pair(tags,pred)
    y=physical_pair(tags,truth)
    a,b=x[::2],x[1::2]
    c,d=y[::2],y[1::2]
    if variant in ("Shuffled","Mislinked"):
        b=b.roll(1,0)
        d=d.roll(1,0)
    # Compare the intervention produced by shifting the measurement origin.
    # Restrict the consistency loss to the overlap between forecasts.
    diff=operator.objective(b-a,d-c)
    overlap=b[:,1:4]-a[:,2:]
    gap=c[:,2:]-d[:,1:4]
    scale=.25+.5*(rms(d[:,1:4])+rms(c[:,2:]))
    con=(rms(overlap+gap)/scale).mean()
    return diff,con

def learn(model,z,y,count,links,variant="Aligned"):
    if count and hasattr(model,"learning"):
        full,extra=model.learning(z,y,count)
        p,f=full[:,model.central],full[-count:]
    else:
        p,f=fields(model,z,count)
        extra=0.
    risk=operator.objective(p,y[:,:16])+extra
    if not count:return risk
    target=y[-count:,16:516].reshape(count,5,100)
    pred=f.reshape(count,5,100)
    aux=operator.objective(pred,target)
    dt=operator.objective(pred[:,2:]-pred[:,1:-1],target[:,2:]-target[:,1:-1])
    cost=risk+.24*aux+.06*dt
    if links and variant!="Unpaired":
        diff,con=paired(pred[-links:],target[-links:],y[-links:,-1],variant)
        if variant=="Ground":
            blind,regret=model.revision(z[-links:],pred[-links:],target[-links:],y[-links:,-1])
            cost=cost+.13*blind+.34*regret+.11*con
        elif variant=="Regret":
            from .revision import scaled,legal_revision
            _,e,t=scaled(z[-links:],pred[-links:],target[-links:],y[-links:,-1])
            cost=cost+.375*legal_revision(e,t)
        elif variant in ("Consistency","Mislinked"):cost=cost+.375*con
        elif variant=="Change":cost=cost+.375*diff
        elif variant=="Revision":
            # Fit the center of the two forecasts. Differences in
            # overlapping predictions are allowed without penalty.
            x=physical_pair(y[-links:,-1],pred[-links:])
            v=physical_pair(y[-links:,-1],target[-links:])
            a,b=x[::2,2:],x[1::2,1:4]
            c,d=v[::2,2:],v[1::2,1:4]
            center=operator.objective((a+b)*.5,(c+d)*.5)
            # Both forecasts change target at the leading edge.
            # Compare their increment to the true increment in training.
            rate=operator.objective(x[1::2,-1]-x[::2,-1],v[1::2,-1]-v[::2,-1])
            cost=cost+.23*center+.145*rate
        else:cost=cost+.30*diff+.075*con
    return cost
