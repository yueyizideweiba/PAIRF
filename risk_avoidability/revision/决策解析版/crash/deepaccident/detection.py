"""Online conflict detection on a 10 Hz log. No label, end frame or future track is an input."""
from collections import defaultdict
import numpy as np

def gap(x,y,h,L,W,X,Y,H,l,w):
    dx=x-X;dy=y-Y
    ca,sa=np.cos(h),np.sin(h)
    cb,sb=np.cos(H),np.sin(H)
    c=np.abs(ca*cb+sa*sb);s=np.abs(ca*sb-sa*cb)
    return np.maximum.reduce((np.abs(dx*ca+dy*sa)-.5*(L+l*c+w*s),np.abs(dx*sa-dy*ca)-.5*(W+l*s+w*c),
        np.abs(dx*cb+dy*sb)-.5*(l+L*c+W*s),np.abs(dx*sb-dy*cb)-.5*(w+L*s+W*c)))

class Watch:
    def __init__(self,ego):
        self.ego=ego
        self.history={}
    def observe(self,frame,rows):
        rows={int(r[0]):r[1:] for r in rows}
        self.history[frame]=rows
        if frame-6 in self.history:del self.history[frame-6]
        e=rows.get(self.ego)
        prev=self.history.get(frame-3,{})
        if e is None or self.ego not in prev:return [],False,0.
        q=[k for k,s in rows.items() if k!=self.ego and abs(s[2]-e[2])<2.5 and np.sum((s[:2]-e[:2])**2)<60**2]
        if not q:return [],False,0.
        xx=np.stack([e]+[rows[k] for k in q])
        ids=[self.ego]+q
        speed=(xx[:,:2]-np.stack([prev.get(k,rows[k])[:2] for k in ids]))/.3
        norm=np.linalg.norm(speed,axis=1)
        speed*=np.minimum(1.,40/np.maximum(1e-5,norm))[:,None]
        dt=np.arange(41)*.05
        pos=xx[:,:2,None]+dt*speed[:,:,None]
        yaw=xx[:,3,None];L=xx[:,4,None];W=xx[:,5,None]
        g=gap(*pos[0],yaw[0],L[0],W[0],*pos[1:].transpose(1,0,2),yaw[1:],L[1:],W[1:])
        contact=bool((g[:,0]<=0).any())
        rel=xx[1:,:2]-e[:2]
        ahead=rel@np.array([np.cos(e[3]),np.sin(e[3])])
        # Do not trigger a forward emergency brake for a pure rear-end threat.
        k=np.flatnonzero((g[:,1:].min(1)<=0.)&(ahead>=-.5*e[4])&(norm[0]>2.)&np.array([i in prev for i in q]))
        return [(q[j],round(float(dt[1+np.argmax(g[j,1:]<=0)]),2),float(g[j,0])) for j in k],contact,float(norm[0])
