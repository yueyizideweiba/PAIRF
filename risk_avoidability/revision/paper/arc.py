"""Evaluate curved paths with the same Gaussian draws in the initial ego basis."""
from core import *
import curvature
def convert(s,es,os,k):
    ar=np.array(k)[:,None,None,None]
    speed=np.linalg.norm([e.velocity for e in es],axis=1)
    dist=longitudinal(speed,np.arange(1,76)/25).reshape(len(es),8,75)[:,[0,1,2,3,5,6,7]][:,:,None]
    angle=dist*ar
    chord=np.sinc(angle/(2*np.pi))*dist
    dx=s[...,0]+dist-chord*np.cos(angle/2)
    dy=s[...,1]-chord*np.sin(angle/2)
    v=s.copy()
    co=np.cos(angle);si=np.sin(angle)
    for x,y in [(0,1),(2,15),(3,6),(5,4)]:
        u,w=(dx,dy) if not x else (s[...,x],s[...,y])
        v[...,x]=u*co+w*si
        v[...,y]=w*co-u*si
    ow,_,ol=np.array([o.dimensions for o in os]).T[:,:,None,None,None]/2
    ew,_,el=np.array([e.dimensions for e in es]).T[:,:,None,None,None]/2
    C,D=abs(v[...,5]),abs(v[...,4])
    for j,t in enumerate([el+C*ol+D*ow,ew+D*ol+C*ow,ol+C*el+D*ew,ow+D*el+C*ew]):
        v[...,7+j]=t
    v[...,12:15]=v[...,7:10]+(s[...,12]-s[...,7])[...,None]
    return v
def curved(part,k):
    es,os,pr,_=zip(*part)
    s,_=inputs(es,os,pr)
    v=convert(s,es,os,k)
    q=quadrature(v,np.zeros((1,2)))[:,:,0]
    return [(r,None) for r in expand(q).clip(0,1)]
if __name__=='__main__':
    curvature.evaluate=curved
    net=J.PredictorQTP(str(ROOT/'full_37.pt'))
    net.model.to(J.device)
    cal=J.CF.load(str(ROOT/'region.json'))
    rows=[v for path in sorted((cache/'coherent').glob('rounD_*.json')) for v in curvature.replay_one(path,net,cal)]
    df=pd.DataFrame(rows,columns='r e f curvature method a either new_actor'.split())
    base=pd.read_csv(here/'study/dense.csv.gz').query('ds=="rounD"')
    m=df.merge(base,on=['r','e','f','method'],validate='one_to_one',suffixes=('','_line'))
    assert len(m)==len(df)==3*sum(base.method=='keep')
    m['changed']=m.a!=m.a_line
    stats=m.groupby(['r','method']).agg(n=('a','size'),changed=('changed','sum'),either=('either','sum'),
        either_line=('either_line','sum'),new_actor=('new_actor','sum'),new_actor_line=('new_actor_line','sum'))
    stats.to_csv(here/'study/curvature.csv')
    print(stats.groupby('method').sum().to_string())
