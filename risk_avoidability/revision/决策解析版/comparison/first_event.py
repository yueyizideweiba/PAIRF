"""Separate inter-neighbor first contact from all events after an ego impact."""
from pathlib import Path
import gzip,json
import pandas as pd
from scipy.stats import binomtest
from compare_agents import order,ref,runs,out,native

def read(folder,scene,mode):
    return json.load(gzip.open(folder/scene/(mode+'.json.gz')))

def eventtimes(r):
    frames={}
    for t,i,j,_ in sorted(r['collisions']):
        # Count intervehicle pairs only. Guardrail contact after an EX
        # impact in merge2/behavior remains in the all-event record.
        if i not in 'EXYABC' or j not in 'EXYABC': continue
        frames.setdefault(''.join(sorted([i,j])),t-r['log'][0]['frame'])
    return frames

def digest(scene,mode,r):
    frames=eventtimes(r)
    fc=min(frames.values(),default=136)
    t1=min((v for p,v in frames.items() if 'E' in p),default=136)
    t2=min((v for p,v in frames.items() if 'E' not in p),default=136)
    assert fc==136 or t1!=t2,(scene,mode,t1,t2)
    first_neigh=int(t2<t1)
    later_neigh=int(t1<t2<136)
    return dict(scene=scene,mode=mode,first_ego=int(t1<t2),first_neighbor=first_neigh,
                later_neighbor=later_neigh,any_neighbor=first_neigh+later_neigh,
                further_pairs=int(len(frames)>1),
                t_ego=t1/20 if t1<136 else None,t_neighbor=t2/20 if t2<136 else None,
                first_pairs='|'.join(sorted([p for p,f in frames.items()if f==fc])),
                times=json.dumps({k:w/20 for k,w in sorted(frames.items())}))

def response(s,mode,base,full):
    """Inspect the first differing physical action of X or Y in a paired trial."""
    frames=eventtimes(base)
    t0=min(frames.values())
    assert frames.get('XY',136)==t0 and not eventtimes(full)
    for i,(a,b) in enumerate(zip(base['log'][:t0],full['log'][:t0])):
        for j in [1,2]:
            if min(1.,max(-a['cmd'][j]*.19,0))!=min(1.,max(-b['cmd'][j]*.19,0)) or max(a['cmd'][j],0)!=max(b['cmd'][j],0):
                return dict(scene=s,mode=mode,first_xy=t0/20,actor='EXYABC'[j],
                            changed=i/20,before_cause=a['cause'][j],after_cause=b['cause'][j],
                            before_acc=a['cmd'][j],after_acc=b['cmd'][j])
    raise AssertionError((s,mode))

def main():
    rows=[];first_diff=[]
    for s in json.loads(Path('frozen.json').read_text()):
        full=read(runs/'test',s,'full')
        old=read(ref/'tests',s,'full')
        assert eventtimes(old)==eventtimes(full)
        for m in order:
            r=read(runs/'test' if m in native+['full'] else ref/'tests',s,m)
            row=digest(s,m,r)
            if m in ('basiceq','behavioreq') and row['first_neighbor'] and not eventtimes(full):
                first_diff.append(response(s,m,r,full))
            rows.append(row)
    df=pd.DataFrame(rows)
    prior=pd.read_csv(out/'test_records.csv')
    both=df.merge(prior,on=['scene','mode'],validate='one_to_one')
    assert len(df)==len(both)==288
    assert (both['any_neighbor']==both['neighbor']).all()
    assert ((both['first_neighbor']+both['first_ego'])==both['contact']).all()
    assert not (both['first_pairs'].fillna('')!=both['initial'].fillna('')).any()
    summary=[]
    base=df[df['mode']=='full'].set_index('scene')
    for m in order:
        x=df[df['mode']==m].set_index('scene')
        q=dict(mode=m,n=len(x))
        for col in ['first_ego','first_neighbor','later_neighbor','any_neighbor','further_pairs']:
            a=x[col];b=base[col];n1=int((a>b).sum());n2=int((a<b).sum())
            q[col]=int(a.sum());q[col+'_lost']=n1;q[col+'_added']=n2
            q[col+'_p']=binomtest(n1,n1+n2).pvalue if n1+n2 else 1.
        summary.append(q)
    summary=pd.DataFrame(summary)
    print(summary[['mode','first_ego','first_neighbor','later_neighbor','any_neighbor','further_pairs']].to_string(index=False))
    df.to_csv(out/'first_records.csv',index=False)
    summary.to_csv(out/'first_summary.csv',index=False)
    changes=pd.DataFrame(first_diff)
    print(changes.to_string(index=False))
    changes.to_csv(out/'first_response.csv',index=False)
if __name__=='__main__':main()
