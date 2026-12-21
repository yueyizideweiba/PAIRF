from plates3 import *
import shapely as sh
def valid(c,x,y):
 road=m.surface(c.ds,c.rid);sh.prepare(road)
 p=np.stack(np.meshgrid(x,y),-1)
 t=c.yaw[0,0,0];u=np.array([np.sin(t),np.cos(t)]);w=c.obj.dimensions[0]/2*np.array([u[1],-u[0]])
 L=c.obj.dimensions[2]*.5*u
 assert np.allclose(c.xy[0,0,-1]-c.center,u*np.linalg.norm(c.xy[0,0,-1]-c.center),atol=.001)
 off=c.xy[0,0,-1]-c.center
 v=sh.covers(road,sh.polygons(p[...,None,:]+np.array([-L+w,L+off+w,L+off-w,-L-w])))
 # exclude initial penetration of another observed body 
 for key,obj in c.cur.items():
  if key==c.e:continue
  h=obj.yaw;f=np.array([np.sin(h),np.cos(h)])*obj.dimensions[2]/2;b=np.array([np.cos(h),-np.sin(h)])*obj.dimensions[0]/2
  norm=np.array([u,[u[1],-u[0]],[np.sin(h),np.cos(h)],[np.cos(h),-np.sin(h)]])
  v &= ((abs((p-obj.position)@norm.T)>(abs(norm@L)+abs(norm@w)+abs(norm@f)+abs(norm@b))).any(-1))
 return v
if __name__=='__main__':
 for key in [X,T]:
  c=current(key);d=np.load(m.out/('compare'+str(c.e)+'.npz'))
  y,pk,ac=d['score'];v=valid(c,d['x'],d['z'])
  print(key,v.sum(),(v*y).sum(),[(((i>.5)-y)[v]!=0).sum() for i in (pk,ac)])
 for key in [('exiD',22,1364,25682),('exiD',53,296,9650),('exiD',74,26,400),('exiD',79,197,5150)]:
  try:
   c=current(key);print(key,c.sel,c.ref,c.tab.query('road')[['action','hit']].values.tolist())
  except Exception as err:print(repr(err))
