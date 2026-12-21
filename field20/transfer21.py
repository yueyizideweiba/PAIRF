"""External driver rules locked after steering reservation. No planner access to the rules."""
from freeze21 import *
import types
families=['distance','stagger','recheck','both']
def simulator():
    src=unseen21.environment().code
    src=src.replace("'signal','occluded','aware'", "'signal','occluded','aware',"+','.join(map(repr,families)))
    assert src.count("'stagger'")==2
    src=src.replace("        aa=np.where(",'''        if kind in ('distance','stagger','recheck','both'):
            # Follower uses a stopping-distance envelope, independent of IDM. No knowledge of C.
            gap=x[idx,lead]-x[:,2]-4.6
            tau=.65+.55*p.margin
            target_speed=np.sqrt((tau*p.limit)**2+np.maximum(0,v[idx,lead]**2+2*p.limit*(gap-2.0)))-tau*p.limit
            react[j,:,0]=np.clip((np.minimum(p.speed+p.db,target_speed)-v[:,2])/.65,-p.limit,2.2)
            # crossing driver checks current speed and whether E can brake to the line
            need_space=np.maximum(0.,de-3.5)
            pass_first=(need_space>speed*speed/(2*p.limit)+speed*.4)&(t>p.wait)&(speed<.9*p.speed)
            go|=(de<-3.8)|(dc<3.25)|pass_first|(speed<.8)
            wait=~go
            if kind in ('recheck','both'):
                dr=p.cx-x[:,2]
                wait|=(dc>3.25)&(dr>0)&(dr<v[:,2]*(p.sight+.4))&(v[:,2]>1.5)
            slow=-np.minimum(p.limit,w[:,3]**2/(2*np.maximum(.25,dc-3.25)))
            react[j,:,1]=np.where(wait,slow,np.clip((p.cross_v-w[:,3])/.5,0,p.accel))
        aa=np.where(''')
    src=src.replace("        a+=np.clip",'''        if kind in ('stagger','both'):
            # Delay drawn independently for C. R retains the original delay.
            offset=np.rint(p.wait*.75/.04).astype(int)
            aa[:,1]=np.where(j>=offset,react[np.maximum(0,j-offset),idx,1],0.)
        a+=np.clip''')
    assert src.count('offset=np.rint')==1
    m=types.ModuleType('alternative_drivers');m.code=src;m.__file__=unseen17.__file__
    exec(compile(src,'independent22','exec'),m.__dict__)
    return m
if __name__=='__main__':
 a.trial17=a.unseen17=simulator()
 for j,k in enumerate(families):
    if j%int(sys.argv[2])==int(sys.argv[1]):
        run('outside',k,8932459+683*j,1152,policies+['hold','solo'])
