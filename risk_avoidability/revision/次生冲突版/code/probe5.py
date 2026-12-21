from plates4 import *
from scipy.interpolate import RegularGridInterpolator
from experiments.solver.exposure import query
def diagnostic():
 c=current(('exiD',79,197,5150))
 for k in (0,1,2,3,4,8,12,16,19):
  print(k,c.tab.road[k],c.tab.w[k],c.tab.hit[k],[(i,gap(c,i,k,1).min().round(2),(gap(c,i,k,1).argmin()+1)/25,((np.where(gap(c,i,k,1)<=0)[0][0]+1)/25 if gap(c,i,k,1).min()<=0 else '')) for i in c.ids if gap(c,i,k,1).min()<.5])
 print('coordinates',np.round(c.xy[1,[0,3,16,19],71],2),c.gt[195][71])
 for key,i,k in [(X,95,9),(T,557,17)]:
  c=current(key);d=np.load(m.out/f'layer{i}.npz');print(key,c.center,c.obj.yaw)
  x,z,a=d['x'],d['z'],d['ex'];print([b.min() for b in [x,z]],[b.max() for b in [x,z]],a.max(),(a[1]-a[0]).min(),(a[1]-a[0]).max())
  print(RegularGridInterpolator((z,x),a.transpose(1,2,0))(c.center[::-1]),query(c.data[c.ids.index(i):c.ids.index(i)+1,[0,k]],n=256)[1].ravel(),c.xy[0,[0,k],-1])
if __name__=='__main__':diagnostic()
