"""Independent follow-up. Frame buckets end at 0.96, 2.00, 2.96, 4 and 4.96 s.
Compare the same frozen model against its temporal and whole-horizon penalties.
No case types or latent driver parameters enter the action selector."""
from batch17 import *
import batch17 as engine,guard17,inspect
timed=ctypes.CDLL(str(Path(__file__).with_name('time18.so')))
timed.paired.argtypes=[ctypes.c_int,ctypes.c_int,buf,buf,buf];timed.paired.restype=None
def compute(obs,poses,valid,pol,prefix):
    n=len(obs);x=np.ascontiguousarray(prefix,dtype='d')
    z=np.zeros((n,30,21,31))
    timed.paired(n,x.shape[1]-1,x,np.ascontiguousarray(np.stack(poses,2),'d'),z)
    w=z[:,:,0,0].copy();assert (w.sum(1)>0).all()
    w/=w.sum(1,keepdims=True)
    e=z[:,:,:,1:].reshape(n,30,21,5,6)
    mx=e.max(3);pred=fields(obs,poses,'mixed')
    F=.7*(w[:,:,None]*mx[:,:,:20,:3].max(3)).sum(1)+.15*(pred[0]+pred[2])
    return F,e[:,:,:20],e[:,:,20:],w
code=inspect.getsource(guard17.rank).replace("    N=(w", """    bins,refbins=e,h
    e=e.max(3);h=h.max(3)
    N=(w""",1).replace("    inc=d.max(-1)","""    inc=d.max(-1)
    if 'timed' in mode:
        inc=(bins-refbins).clip(min=0).max((3,4))""")
exec(code,vars(guard17))
engine.predict17=compute
jobs=[('restart',4027151),('resume',4027169),('aware',4027177),('occluded',4027193),('cross',4027199)]
p=['hold','renew17solo','renew17plain','renew17resplain','renew17res','renew17restimed','renew17rescover','renew17restimedcover']
if __name__=='__main__':
 for k,s in jobs[int(sys.argv[1])::int(sys.argv[2])]:run('extra18',k,s,1536,p,block=96)

