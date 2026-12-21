"""Exploratory alternative, never used to replace the frozen comparison.
When the continuation itself is expected to terminate, penalties for its post-contact
paths can discourage necessary emergency action. Compare (i) pathwise deletion and 
(ii) deferring the extra term if most reference branches include any collision."""
from trial15c import *
import model15c
saved=model15c.positive
def penalty(edge,anchor,w,mode,direct=3):
    p=saved(edge,anchor,w,mode,direct)
    if 'majority' in mode:
        safe=(anchor.max(axis=-1)<1.)[:,:,0]
        p*=((safe*w).sum(axis=1)>.5)[:,None]
    return p
model15c.positive=penalty
if __name__=='__main__':
    label,kind,seed,size=sys.argv[1:5]
    for m in sys.argv[5:]:
        job(label,kind,int(size),int(seed),'renewfreebgtailexchange'+m)
