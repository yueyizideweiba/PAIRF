"""No differences inferred from marginal counts. Verify matched raw scenarios and compare decisions at identical prefixes."""
from pathlib import Path
import pandas as pd, json, gzip, sys,os
from analysis5 import dif
from auditbench17 import D,close,inc
from traffic17 import ids
methods=['timed','aligned','remove','ego','average','bypass']
def read_files(partial,cache):
 x=pd.read_csv(D/'public.csv')
 z=pd.read_csv(D/'public_smart.csv')
 exp=pd.concat([x[x.method=='hybrid'][['j','bg','hit','road','goal']],z[z.method=='hybrid'].assign(bg='smart')[['j','bg','hit','road','goal']]])
 assert len(exp)==674
 if cache:
    return { (b[0],b[1]):b[2] for b in map(json.loads,gzip.open(D/'all18.jsonl.gz','rt')) }
 records={}
 for j,bg,hit,road,goal in exp.itertuples(index=False,name=None):
    try:
        if bg=='smart':
            v=json.loads((D/f'smart18_{j}.json').read_text())
            original=json.loads((D/f'traffic_{j}.json').read_text())['hybrid']
        else:
            p=Path(os.environ['U'])
            v={m:json.loads((p/'e18'/f'{j}_{m}_{bg}.json').read_text()) for m in methods}
            original=json.loads((p/'base17'/f'{j}_hybrid_{bg}.json').read_text())
    except FileNotFoundError:
        if partial:continue
        raise
    for f in ['hit','road','goal','events','steps','n','scenario','ego','used']:
        assert v['bypass'][f]==original[f],(j,bg,f,v['bypass'][f],original[f])
    assert (hit,road,goal)==tuple(v['bypass'][f] for f in ['hit','road','goal'])
    assert all((q['method'],q['j'],q['bg'],q['scenario'],q['ego'])==(m,j,bg,original['scenario'],original['ego']) for m,q in v.items())
    records[j,bg]=v
 if not partial:
    with gzip.open(D/'all18.jsonl.gz','wt') as o:
        for (j,bg),v in records.items():o.write(json.dumps([int(j),bg,v])+'\n')
 return records
def audit(partial=False,cache=False):
 records=read_files(partial,cache)
 if not partial:assert len(records)==674
 rows=[];changes=[]
 for (j,bg),v in records.items():
    t=min(o['steps'] for o in v.values())
    for m in methods:
        q=v[m]
        row={k:q[k] for k in ['j','scenario','bg','method','hit','road','goal','steps','changed','delta','used','Q','both','alarms']}
        row['events']=len(q['events'])
        row['time']=t
        for nee,flag in [('ego',True),('others',False)]:
            h=close(v['bypass'],t,flag)
            g=close(q,t,flag)
            row['diff_'+nee]=inc(g,h)
            row['max_'+nee]=max([0.]+list(g.values()))
            row['added_'+nee]=int(any(ss==1 and h.get(key,0)<1 for key,ss in g.items()))
        row['new_bg']=sum(st<=t and v['bypass']['events'].get(p,t+1)>t for p,st in q['events'].items())
        for c in ('remove','aligned','ego','bypass'):
            seq=[(l,o[m],o[c]) for l,o in q['decisions'] if o[m][2]!=o[c][2]]
            row['diffvs_'+c]=int(bool(seq))
            if seq:
                l,b,k=seq[0]
                s2=[(i,b[m],b[c]) for i,b in v[c]['decisions'] if b[m][2]!=b[c][2]]
                assert s2 and (l,b,k)==s2[0],(j,bg,m,c,l,s2[:1])
                changes.append(dict(j=j,bg=bg,arm=m,ref=c,command_index=l,original=b[0],solo=b[1],choice=b[2],ref_choice=k[2],P=b[3],ego_reduction=b[4],hit=q['hit'],ref_hit=v[c]['hit']))
            else:
                for col in ['hit','road','goal','events','steps','close']:
                    assert q[col]==v[c][col],(j,bg,m,c,col)
        rows.append(row)
 a=pd.DataFrame(rows);changes=pd.DataFrame(changes)
 report=a.groupby(['bg','method']).agg(dict(j='size',hit='sum',road='sum',goal='sum',events='sum',new_bg='sum',added_ego='sum',added_others='sum',diffvs_remove='sum',diffvs_ego='sum',diffvs_bypass='sum',diff_ego='mean',diff_others='mean'))
 print(report.round(6).to_string())
 if partial:return
 pairs=[]
 for bg,b in a.groupby('bg'):
    for m in ['timed','aligned']:
        y=b[b.method==m].set_index('j')
        for name,df in b.groupby('method'):
            x=df.set_index('j');assert x.index.equals(y.index)
            for f in ['hit','goal','road','added_ego','added_others','new_bg']:
                pairs.append([bg,m,name,f,*dif(x[f].values>0,y[f].values>0)])
 pd.DataFrame(pairs,columns='bg arm ref event lost gained pp lower upper p'.split()).to_csv(D/'paired18.csv',index=False)
 a.to_csv(D/'public18.csv',index=False)
 changes.to_csv(D/'first_differences18.csv',index=False)
 report.to_csv(D/'result18.csv')
if __name__=='__main__':audit('--partial' in sys.argv,'--replay' in sys.argv)

