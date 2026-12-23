"""OpenDRIVE lane polygons from CARLA. Planar projection restricted to local height."""
from functools import lru_cache
from pathlib import Path
import shapely as sh
import numpy as np
@lru_cache(None)
def strips(town):
    z=np.load(Path('geo')/(town+'.npz'))
    return {k:z[k] for k in z.files}
def local(town,x,y,z):
    parts=[]
    for key,a in strips(town).items():
        keep=((a[:,1]-x)**2+(a[:,2]-y)**2<95**2)&(np.abs(a[:,3]-z)<4.5)
        if not keep.any():continue
        for seg in np.split(a,np.flatnonzero(np.diff(keep))+1):
            if len(seg)<2 or abs(seg[0,3]-z)>=4.5 or np.linalg.norm(seg[0,1:3]-[x,y])>=95:continue
            mid=seg[:,1:3].copy()
            for ix,j in [(0,1),(-1,-2)]:
                d=mid[ix]-mid[j]
                mid[ix]+=.085*d/max(1e-7,np.linalg.norm(d))
            off=np.c_[-np.sin(seg[:,4]),np.cos(seg[:,4])]*seg[:,5,None]*.5
            parts.append(sh.Polygon(np.r_[mid+off,(mid-off)[::-1]]).buffer(0))
    area=sh.union_all(parts).simplify(.002)
    sh.prepare(area)
    return area
def corners(exy,ang,L,W):
    ct,st=np.cos(ang),np.sin(ang)
    return exy[...,None,:]+(np.stack((ct,st),-1)[...,None,:]*np.array([1,-1,-1,1])[:,None]*L+np.stack((-st,ct),-1)[...,None,:]*np.array([1,1,-1,-1])[:,None]*W)*.5
def supported(area,corner):
    idx=sh.intersects_xy(area,*np.moveaxis(corner,-1,0)).all(-1)
    idx[idx]=sh.covers(area,sh.polygons(corner[idx]))
    return idx
