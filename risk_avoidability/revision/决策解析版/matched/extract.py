from analyze import *
import subprocess,io
p=Path(__file__).resolve().parent
def get(folder):
 a=read(p.parent/folder/'results')
 ref=a['stop'];y=a['throughFree']
 keys=ref[ref.sequence!=y.sequence]
 k=keys.index
 d=pd.DataFrame(index=k)
 d['t']=[5*next(i for i,(m,n) in enumerate(zip(p,q))if m!=n) for p,q in zip(ref.loc[k,'sequence'],y.loc[k,'sequence'])]
 assert all(u[:j//5]=='S'*(j//5) and v[j//5]=='S' for u,v,j in zip(keys.sequence,y.loc[k,'sequence'],d.t))
 d['h']=[(ord(s[j//5])-65)//6-3 for s,j in zip(keys.sequence,d.t)]
 d['b']=[(ord(s[j//5])-65)%6 for s,j in zip(keys.sequence,d.t)]
 subprocess.run(['g++','-O3','-std=c++17',folder+'.cpp','-o',folder+'.out'],check=True)
 seq=[]
 for suite,seed in k.droplevel(2).unique():
    seq.append(subprocess.check_output(['./'+folder+'.out',str(suite),'512',str(seed)]))
 z=pd.read_csv(io.BytesIO(b''.join(seq)),names='seed suite case t de dc dr v c r f gf lag theta r1 r2 r5 r10 r15 r20 c1 c2 c5 c10 c15 c20'.split())
 d=d.reset_index().merge(z,on=['seed','suite','case','t'],validate='1:1').set_index(['suite','seed','case'])
 assert len(d)==len(k)
 for i,j in zip(['x','y','w'],[ref,y,a['hold']]):
    for name in ('ego','other','new','total','passed','hardbrake','minER','minRC','minEC','stop','mask','shadow'):
      d[i+name]=j.loc[d.index,name].to_numpy()
 d.to_csv(folder+'.csv',float_format='%.10g')
 print(folder,len(d))
for name in ('complete','joint','arrival','clearance','independent'):get(name)
