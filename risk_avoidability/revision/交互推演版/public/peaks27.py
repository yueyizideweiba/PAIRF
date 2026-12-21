"""Export every eligible alternative at two pre-identified disagreements in 6387."""
import gzip,inspect,json,sys
from pathlib import Path
import numpy as np, pandas as pd
B=Path(__file__).resolve().parent
def generate():
    from fast5 import setup
    setup()
    import audit9
    sys.modules['pairs5']=audit9
    import local27 as q
    rows=[]
    def watch(self,keys,bg,varying,h,ok,f,cost,N,P,D,result):
        t=self._current_step
        if t not in [3,18]:return
        data=bg*varying[:,None,:]
        ref=data[:,h,:]
        def peak(x):
            b,j=np.unravel_index(np.argmax(x),x.shape)
            if x[b,j]<=0:return ('',-1,-1,-1)
            i,k,t=keys[j]
            return ('idm' if b==0 else 'cv', int(self.hist[-1][i,8]),int(self.hist[-1][k,8]),t+1)
        for a in np.flatnonzero(ok):
            now=data[:,a,:]
            rows.append([t,a,float(self._vel_array[a]),float(self._off_array[a]),int(a==h),int(a==result['matched'][2]),
                      int(a==result['without'][2]),int(a==result['direct'][2]),f[a],cost[a],N[a],P[a],D[a],
                      *peak(np.minimum(now,ref)),*peak(np.maximum(now-ref,0)),*peak(now)])
    body=inspect.getsource(q.select27)
    body=body.replace(' self.ledger.append(result)',' watch(self,keys[ne:],bg,varying,h,ok,f,cost,N,P,D,result)\n self.ledger.append(result)')
    scope={**vars(q),'watch':watch}
    exec(body,scope);q.select27=scope['select27']
    a=q.trial(6387,'matched','idm')
    expected=json.loads(Path('results/6387_pair_idm.json').read_text())['matched']
    assert a==expected
    cols='frame index velocity lateral anchor matched without direct f cost N P D'.split()+[name+'_'+feature for name in ('N','P','D') for feature in ('branch','first','second','horizon')]
    pd.DataFrame(rows,columns=cols).to_csv(B/'peaks6387.csv',index=False,float_format='%.12g')
def check():
    x=pd.read_csv(B/'peaks6387.csv')
    assert len(x)>0
    for t,z in x.groupby('frame'):
        for m,v in [('matched',z.N+z.P),('without',z.N),('direct',z.D)]:
            assert z.loc[(z.f+z.cost+v).idxmin(),m]==1
        assert ((z.N+z.P-z.D)>=-1e-10).all()
    print(x.round(6).to_string(index=False))
if __name__=='__main__':
    if '--replay' not in sys.argv:generate()
    check()
