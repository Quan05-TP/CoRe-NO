"""Only the selected 75 scalar values are inputs. Archives stay with the curator."""
import numpy as np

# Index time goes up to 40 inclusive for observations. Response is 42 minus 41.
# Order of coordinates is horizontal then vertical.
CENTER=np.array([(i,j)for i in range(8,12)for j in range(8,12)])
RING=np.array([(i,z)for z in (4,15)for i in (6,8,9,10,11,13)]
              +[(x,j)for x in (4,15)for j in (7,9,10,12)])
PAIR=np.array([(i,z)for z in (4,15)for i in range(7,13)]+[(4,8),(4,11),(15,9)])
# A 15-station aperture sampling across four edges.
APERTURE=np.array([(i,z)for z in (4,15)for i in (6,8,10,11,13)]
                  +[(4,8),(4,10),(4,12),(15,8),(15,11)])
# A shared set of stations for competing strategies. Duplicates removed.
SITES=np.unique(np.concatenate((RING,PAIR,APERTURE)),axis=0)
LAGS=(0,1,2,3,4,5,6,7,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40)
PICK=(40-np.array(LAGS))[:,None]*400+(SITES[:,0]*20+SITES[:,1])[None,:]
if np.any(((SITES>=5)&(SITES<15)).all(1)):
    raise ValueError("interior point")

def compress(stack,truth):
    import torch
    if stack.ndim!=4 or tuple(stack.shape[1:])!=(43,20,20):
        raise ValueError("bad stack")
    n=len(stack)
    ix=torch.as_tensor(PICK.flatten(),device=stack.device)
    z=stack.reshape(n,-1).index_select(1,ix).reshape(n,len(LAGS),len(SITES))
    y=(stack[:,42,8:12,8:12]-stack[:,41,8:12,8:12]).reshape(n,16)
    return dict(x=z,y=y,truth=truth)
