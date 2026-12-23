"""Recheck the two action-switch examples from original LevelX tracks and oriented boxes."""
from pathlib import Path
import argparse, sys
from types import SimpleNamespace
import pandas as pd
import numpy as np
import shapely as sh


def boxes(xy, theta, w, l):
    """Corner rotation from the published x,z heading convention."""
    c, s = np.cos(theta), np.sin(theta)
    P = np.array([[1,1],[-1,1],[-1,-1],[1,-1]]) * [l/2,w/2]
    return sh.polygons(xy[...,None,:] + P @ np.stack((s,c,c,-s),axis=-1).reshape((*theta.shape,2,2)))


def case(root, ds, rec, ego, frame, actions, expected):
    from maneuver import poses, ts, road_test, surface, B, L
    source = root / 'highD_inD_exiD_rounD' / (ds+'-dataset') / 'data'
    table = pd.read_csv(source/f'{rec:02d}_tracks.csv',usecols=range(11))
    table = table[table.frame.between(frame,frame+75)].copy()
    e = table[(table.trackId==ego)&(table.frame==frame)].iloc[0]
    state = SimpleNamespace(velocity=np.array([e.xVelocity,e.yVelocity]),
                            yaw=np.deg2rad(90-e.heading), position=np.array([e.xCenter,e.yCenter]),
                            dimensions=np.array([e.width,1.,e.length]))
    pose=poses([state])
    xy, th = pose[0][0], pose[1][0]
    valid,_ = road_test([state],pose,surface(ds,rec))
    near = table[(table.trackId!=ego)&(table.frame>frame)]
    n=near.frame.to_numpy()-frame-1
    a=np.deg2rad(90.-near.heading.to_numpy())
    p=near[['xCenter','yCenter']].to_numpy()
    w,l=near.width.to_numpy(),near.length.to_numpy()
    assert (w>0).all() and (l>0).all()
    other = sh.polygons(p[:,None,:]
             + np.array([[1,1],[-1,1],[-1,-1],[1,-1]])[None,:,:]
             * np.stack([l,w],axis=1)[:,None,:]/2
             @ np.stack([np.sin(a),np.cos(a),np.cos(a),-np.sin(a)],axis=1).reshape(-1,2,2))
    for k in actions:
        assert valid[0,k]
        for j,delay in enumerate([.7,1.1]):
            own=boxes(xy[j,k],th[j,k],e.width,e.length)
            intersects=sh.intersects(own[n],other)
            theta=th[j,k,n]
            diff=xy[j,k,n]-p
            c=np.abs(np.cos(theta-a));s=np.abs(np.sin(theta-a))
            def sep(angle,A,B,C,D):
                dx, dz=diff.T
                return np.maximum(abs(dx*np.sin(angle)+dz*np.cos(angle))-(A+C*c+D*s)/2,
                                  abs(dx*np.cos(angle)-dz*np.sin(angle))-(B+C*s+D*c)/2)
            margin=np.maximum(sep(theta,e.length,e.width,l,w),sep(a,l,w,e.length,e.width))
            np.testing.assert_array_equal(margin<=0,intersects)
            t=np.argmin(margin)
            print(ds,rec,ego,frame,'action',k,'delay',delay,'nearest',near.trackId.iloc[t],
                 'at',ts[n[t]],'gap',round(margin[t],6),'hits',sorted(set(near.trackId[intersects])))
            if j==0:
                m=margin.min()
            else:
                np.testing.assert_allclose(min(m,margin.min()),expected[k],atol=1.e-5)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    root=p.parse_args().root.resolve()
    sys.path[:0]=[str(root/'revision/triad'), str(root), str(root.parent)]
    import os
    os.chdir(root)
    case(root,'exiD',55,262,8900,[0,8,9],{0:-1.157827,8:-.012025,9:.117640})
    case(root,'rounD',21,556,21205,[0,13,19,9],{0:-.877748,13:-.088898,19:.240122,9:.146168})
