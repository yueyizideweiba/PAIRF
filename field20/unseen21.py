"""Independent driver rules; frozen in advance. Simulator-only policies, invisible at decision time."""
from pulse21 import *
import types
scenes=['reveal','watch','courtesy','queue','commit','cautious']
def environment():
    src=unseen17.code.replace("'signal','occluded','aware'", "'signal','occluded','aware',"+','.join(map(repr,scenes)))
    assert src.count("'cautious'")==2
    src=src.replace('        aa=np.where(','''        if kind in ('reveal','watch','courtesy','queue','commit','cautious'):
            dx=p.cx-x[:,2]; dy=-y[:,3]
            tr=dx/np.maximum(.5,v[:,2]);te=de/np.maximum(.5,speed);tc=dy/np.maximum(.5,w[:,3])
            # progress towards the crossing after an initial observation; actual time to clear from rest is finite
            clear=(np.sqrt(w[:,3]**2+2*p.accel*np.maximum(0.,dy+3.6))-w[:,3])/p.accel
            can_go=(de<-3.8)|(te>clear+p.gap)|(speed<1.2)
            rear_ok=(dx<-3.8)|(tr>clear+p.margin)|(v[:,2]<1.)
            if kind in ('reveal','watch'):
                # sight of road opens at random time, approach at cruise beforehand
                go |= ((t>=p.wait)&can_go)|(dy<3.5)
                wait=(t>=p.wait)&(~go)
            if kind in ('courtesy','queue'):
                # Two-car gap test. Once actually moving, the pedestrian crossing zone cannot be used for waiting.
                go |= (can_go&rear_ok&(t>=p.wait*.5))|(dy<3.5)
                wait=(~go)|((dy>4.5)&(~rear_ok)&(tr<1.8))
            if kind in ('commit','cautious'):
                # Yield until the passing vehicle clears, stops or the crossing driver times out.
                go |= (de<-3.6)|(speed<1.5)|(t>1.35+p.wait)|(dy<3.5)
                wait=(~go)&(te<tc+p.gap+.35)
            slow=-np.minimum(p.limit,w[:,3]**2/(2*np.maximum(.25,dy-3.45)))
            react[j,:,1]=np.where(wait,slow,np.clip((p.cross_v-w[:,3])/.45,0,p.accel))
            if kind in ('watch','queue','cautious'):
                # rear driver checks stopping distance in addition to following the leader
                stop_dist=v[:,2]**2/(2*p.limit)+v[:,2]*p.lag+4.
                hazard=(dx>0)&(dx<stop_dist+2.)&(dy>-3.4)&(dy<3.4+w[:,3]*np.minimum(p.sight,tr+p.margin))
                react[j,:,0]=np.where(hazard,np.minimum(react[j,:,0],-np.minimum(p.limit,v[:,2]**2/(2*np.maximum(.3,dx-4)))),react[j,:,0])
        aa=np.where(''')
    m=types.ModuleType('unknown_drivers'); m.__file__=unseen17.__file__;m.code=src
    exec(compile(src,'independent21','exec'),m.__dict__)
    return m
plan=[(k,6834109+67*j,1536) for j,k in enumerate(scenes)]
modes='hold solo buffer bufferplain bufferraw buffermean exact origsolo origbuffer'.split()
if __name__=='__main__':
    m=environment()
    a.trial17=a.unseen17=m
    for kind,s,n in plan[int(sys.argv[1])::int(sys.argv[2])]:run('hidden',kind,s,n,modes)
