"""Frozen exterior coordinates, independent of any collection of targets."""
SEEDS=(460171,460181,460189,460211,460217,460231,460247,460267)
BUDGET=dict(fixed=16384,batch=128,limit=135.,quantum=256,maximum=262144,lr=.00054)
PRIOR="a38281a1e1b8cecb7b577db8012299694ad96e06694260f7a97575ca687dc2f8"
CLOCKS=("fixed","time")
LAYOUTS=("Cover","Cross","Even")
CORE=[(i,j)for i in range(8,12)for j in range(8,12)]
def rot(p):
    return (19-p[1],p[0])


def rotate(points,i):
    for _ in range(i):
        points=[rot(p)for p in points]
    return points


def points(key):
    if key=="Cross":
        p=[(4,i)for i in range(8,12)]+[(3,i)for i in range(9,11)]
        v=[k for i in range(4)for k in rotate(p,i)]+[(8,3)]
    elif key=="Ring":
        p=[(4,i)for i in (5,7,9,10,12,14)]
        v=[k for i in range(4)for k in rotate(p,i)]+[(4,4)]
    elif key=="Cover":
        v=[(4,5),(8,3)]+[(i,j)for i in range(8,15)for j in (4,15)]+[(15,4)]+[(15,i)for i in range(6,14)]
    elif key=="Even":
        p=[(4,i)for i in range(4,15)]
        wall=[k for i in range(4)for k in rotate(p,i)]
        v=[wall[44*i//25]for i in range(25)]
    else:raise ValueError(key)
    assert len(set(v))==len(v)==25
    assert all(max(abs(2*i-19),abs(2*j-19))>=11 for i,j in v)
    return v



BASIC=("Dense","Conv","DeepONet","Fourier","Attention")
def order(slot):
    v=[(k,p)for j,k in enumerate(BASIC)for p in LAYOUTS[j%3:]+LAYOUTS[:j%3]]
    return v[slot:]+v[:slot]
