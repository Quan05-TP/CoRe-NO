"""Transfer probes for dispersion and clock ambiguity on simulations only.

These generators are additional development diagnostics. Their samples
never enter any predictor training or calibration. They are not field
measurements and should not be counted as independent public systems.
"""
import numpy as np


def waves(coords,g,n,kind):
    # Slowness is allowed to differ between coordinate axes.
    x,y,t=coords.T.astype(float)
    x,y=x-9.5,y-9.5
    # Angular frequency of a lowpass response and spatial cutoffs.
    def random(a,b):
        return g.uniform(a,b,(n,1))
    def scale(a,b):
        return np.exp(random(np.log(a),np.log(b)))
    k=scale(.26,1.50)if kind%2==0 else scale(1.35,3.30)
    w=scale(.52,2.53)
    aspect=scale(.74,1.3)
    width=w*t
    f=0.
    # Smooth sources, reflection delays and a diffuse tail.
    if kind in (0,1):
        launch=random(-9.,9.)
        for j in range(9):
            az=random(-np.pi,np.pi)
            slope=np.sqrt(1.-random(-1.,1.)**2)
            r=scale(20.,130.)
            d=k*(x*aspect*np.cos(az)+y/aspect*np.sin(az))*slope
            path=np.sqrt((r*r-2.*r*d+k*k*((x*aspect)**2+(y/aspect)**2)).clip(.01))
            tau=width-(path-r)-launch
            if j:tau-=random(.6,10.)+.9*j
            # Windowed impulse with signed reflection.
            h=np.sinc(tau/np.pi)*(.5+.5*np.cos((tau/11.).clip(-np.pi,np.pi)))
            f+=h*r/path*(1. if j==0 else random(-1.,1.)/j**.31)
    else:
        for j in range(68):
            az=random(-np.pi,np.pi)
            slope=np.sqrt(1.-random(-1.,1.)**2)
            freq=random(.14,1.)
            r=slope*k*(x*aspect*np.cos(az)+y/aspect*np.sin(az))
            f+=np.cos(freq*(r-width)+random(-np.pi,np.pi))*random(-1.,1.)
    return f+g.standard_normal(f.shape)*f[:,:67].std(1,keepdims=True)*scale(.0002,.034)


def plumes(coords,g,n,kind):
    # Advected patterns of a saturated scalar. The same spatial
    # form can be persistent, slowly evolving, or completely refreshed.
    x,y,t=coords.T.astype(float)
    x,y=x-9.5,y-9.5
    def draw(a,b):return g.uniform(a,b,(n,1))
    size=np.exp(draw(np.log(.075),np.log(1.25)))
    motion=np.exp(draw(np.log(.025),np.log(.74)))
    angle=draw(-np.pi,np.pi)
    vel=draw(-1.,1.)
    strength=1.+g.exponential(.9,(n,1))
    f=0.
    for k in range(18):
        az=draw(-np.pi,np.pi)
        w=size*np.exp(draw(-1.,.94))
        phi=w*(x*np.cos(az)+y*np.sin(az))
        theta=draw(-np.pi,np.pi)
        if kind in (0,1):
            r=motion*t*(np.cos(az-angle)+vel*draw(-.65,.65))
            f+=np.cos(phi+theta-r)*draw(-1.,1.)
        else:
            phase=g.uniform(-np.pi,np.pi,(n,7))[:,t.astype(int)+4]
            f+=np.cos(phi+phase)*draw(-1.,1.)
    a=f*strength/3.
    if kind%2:return np.exp(-1.6*(a-1.6)**2)
    return np.tanh(a)


def build(xyz,n=256):
    assert xyz.shape==(387,3)
    from design43.forward import columns
    idx=columns()
    use=np.r_[idx,np.arange(355,387)]
    g=np.random.default_rng(44174381)
    samples=[]
    for gen in (waves,plumes):
        for kind in range(4):
            f=gen(xyz[use],g,n,kind)
            q=np.full((n,371),np.nan,np.float32)
            q[:,idx]=f[:,:83]
            q[:,355:]=f[:,83:99]-f[:,99:]
            samples.append(q)
    return np.concatenate(samples)


@np.errstate(all="raise")
def metrics(x,y):
    def loss(z):
        return np.linalg.norm(z.astype(float).reshape(8,-1,16),axis=2).mean(1)
    return loss(x-y)/loss(y)


def test_bank():
    from design43 import laboratory as L
    return build(L.geometry(L.rolls.Layer(13000.,.005,"cpu")).numpy())
