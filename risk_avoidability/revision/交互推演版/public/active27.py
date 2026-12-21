"""Post-hoc diagnosis of the four NEW scenes with one or more background contacts.
One independent matched-policy run per scene, with a read-only edge observer."""
import os,json,sys,inspect,gzip
from pathlib import Path
import pandas as pd,numpy as np
B=Path(__file__).resolve().parent
episodes={j:v['matched'] for j,_,_,v in map(json.loads,gzip.open(B/'records.jsonl.gz','rt'))}
def run():
    from fast5 import setup
    setup()
    import audit9
    sys.modules['pairs5']=audit9
    import local27 as q
    records=[]
    def watch(self,keys,bg,varying,varying15,ok,old,live,common,result):
        step=self._current_step
        for key,t in events.items():
            pair=tuple(map(int,key.split('-')))
            if step>=t:continue
            ix=[i for i,p in enumerate(keys) if p is not None and p[:2]==pair]
            vars0=bool(varying[:,ix].any())
            same=bool(varying15[:,ix].any())
            if ix:
                mag=(np.ptp(bg[:,ok][:,:,ix],axis=1)*varying[:,ix]).max()
                near=bg[:,ok][:,:,ix].max()
            else:
                mag=near=0.
            records.append([j,key,t,step,int(ok.sum()),int((ok&old).sum()),int(bool(ix)),float(near),float(mag),int(vars0),int(same),int(result['matched'][2]!=result['without'][2])])
    src=inspect.getsource(q.select27)
    src=src.replace(' self.ledger.append(result)',' watch(self,keys[ne:],bg,varying,varying15,ok,old,live,common,result)\n self.ledger.append(result)')
    scope={**vars(q),'watch':watch}
    exec(src,scope);q.select27=scope['select27']
    exec(q.trialcode.replace('commands=[]','commands=[]; recorded=[]').replace('commands.append(p.pdm.ledger[-1])','commands.append(p.pdm.ledger[-1]);recorded.append(t)').replace("out['close']=close","out['times']=recorded;out['close']=close"),vars(q))
    logs=[]
    for j,expected in episodes.items():
        if not expected['events']:continue
        events=expected['events'];records.clear()
        z=q.trial(j,'matched','idm')
        times=z.pop('times')
        assert z==expected,j
        logs.append([j,times,records.copy()])
        print('verified',j,flush=True)
    with gzip.open(B/'actual.jsonl.gz','wt') as f:
        for row in logs: f.write(json.dumps(row,separators=(',',':'))+'\n')
def check():
    out=[]
    for j,times,rows in map(json.loads,gzip.open(B/'actual.jsonl.gz','rt')):
        z=episodes[j]
        assert len(times)==z['used']
        for key,t in z['events'].items():
            a=pd.DataFrame(rows,columns='j pair event step n n15 scored level spread vary vary15 diff'.split())
            b=a[(a.pair==key)&(a.step<t)&a.step.isin(times)]
            assert (b.vary>=b.vary15).all() and (b.n>=b.n15).all()
            out.append(dict(j=j,scenario=z['scenario'],pair=key,step=t,pdm_steps=sum(i<t for i in times),
                     choices15=(b.n15>1).sum(),choices=(b.n>1).sum(),vary15=b.vary15.sum(),vary=b.vary.sum(),
                     max_spread=b.spread.max() if len(b) else 0,changes=b['diff'].sum()))
    x=pd.DataFrame(out)
    assert len(x)==sum(len(z['events']) for z in episodes.values())
    path=B/'actual.csv'
    text=x.to_csv(index=False,float_format='%.12g')
    if '--replay' in sys.argv:assert text==path.read_text()
    else:path.write_text(text)
    print(x.to_string(index=False))
if __name__=='__main__':
    if '--replay' not in sys.argv:run()
    check()
