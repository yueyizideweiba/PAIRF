"""Bounded diagnostic after the confirmation set. No change to its reported results."""
from grid import *
def build():
    out={}
    for i,(dt,ds,dx,law) in enumerate([(-.095,.23,.7,'idm'),(.095,-.23,-.7,'safe')]):
        spec=dict(
            left=cut(28+dt,12+ds,2.10+dt,dx,branch='oppL'),
            crossing=cut(28+dt,12+ds,1.85+dt,dx),
            merge=merge(30+dt,13+ds,1.60+dt,dx),
            middle=stopped(32+2*dt,14+ds,offset=dx,lead=13.5+dx))
        for k,v in spec.items():
            v.update(law=law,delay=[0,11+2*i,9+i,8+i,9,10])
            out[k+str(i)]=camera(k,v)
    return out
if __name__=='__main__':
    Path('diagnostic.json').write_text(json.dumps(build(),indent=1))
