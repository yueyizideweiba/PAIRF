"""Road-geometry comparison. Legacy records lacked pitch and roll."""
import numpy as np,gzip,json,shapely
from check import footprint,roads,save
from layout import axis,coord
old=list(json.load(gzip.open('historical.json.gz')).values())[0]
x=np.c_[old['xyz'],np.zeros((361,2))]
y=np.load('corrected.npy')
r=roads('Town10HD_Opt');lane=np.load('Town10HD_Opt.npz')['curve']
dim=json.load(gzip.open('camera/left0/111full.json.gz'))['boxes'][0]
rows=[]
for k,data in [('legacy',x),('new',y)]:
    poly=footprint(data[:,None],dim)[:,0]
    off=~shapely.covers(r,poly)
    d=shapely.area(shapely.difference(poly,r))
    centre=~shapely.covers(r,shapely.points(data[:,:2]))
    print(k,'miss',np.where(centre)[0]/20,'body',np.where(off)[0]/20,'area',d.max())
    for i,(pt,area) in enumerate(zip(data,d)):
        s,err=coord(lane,*pt[:2])
        rows.append(dict(version=k,sec=i/20,x=pt[0],y=pt[1],s=s,offset=err,area=area,center_miss=int(centre[i])))
print('distance t<=14',np.max(np.linalg.norm(x[:281,:2]-y[:281,:2],axis=1)),'end',np.linalg.norm(x[-1,:2]-y[-1,:2]))
save('correction.csv',rows)
