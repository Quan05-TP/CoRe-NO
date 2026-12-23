"""Counterexample for differentiating a least-norm robust field with detached weights."""
import torch
from ..h19.shelter import fit_hull
from ..h19.scenarios import combine

def line(u,steps,angle=.01,track=False):
    # The two vertices after contamination occur at x = -1,+1.
    # y = angle + u*x rotates the segment. At u = 0 its correct
    # nearest point moves horizontally at speed -angle.
    x=u.new_tensor([-2.,2.])
    v=torch.stack((x,angle+u*x),1)[None]
    prior=u.new_tensor([[.68,.32]])
    # Choose the x values to center the contamination interval at x=0
    # with fixed alpha 1/2 and the above posterior.
    v=v.clone()
    v=v-0.5*combine(v,prior)[:,None,:]*v.new_tensor([1.,0.])
    y=angle+u*v[0,:,0]
    v=torch.stack((v[0,:,0],y),1)[None]
    p,r,c=fit_hull(v,prior,u.new_tensor([[.5]]),steps,track=track)
    return combine(v,p*r)[0]

def study():
    for angle in (1.,.1,.01,.001):
        s=torch.tensor(0.,dtype=torch.float64,requires_grad=True)
        direct=torch.autograd.functional.jacobian(lambda u:line(u,5,angle),s)
        eps=1e-5*angle
        diff=(line(s+eps,5,angle)-line(s-eps,5,angle))/(2.*eps)
        tan=torch.autograd.functional.jacobian(lambda u:line(u,5,angle,True),s)
        print(angle,"backward",direct.tolist(),"finite",diff.tolist(),"tangent",tan.tolist())

if __name__=="__main__":study()
