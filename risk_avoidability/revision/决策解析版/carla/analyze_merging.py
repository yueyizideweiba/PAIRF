from analysis import *
import json

def compare(group='test'):
    scene=[('before','full'),('after','full'),('after','direct'),('after','noP')] if group=='test' else [('ordinary','full'),('cautious','full')]
    summary=[]
    rows=[]
    for root,mode in scene:
        for f in sorted(Path(root).glob('*/'+mode+'.json.gz')):
            item=row(f)
            item.update(method=root+'_'+mode)
            z=read(f)
            ref=read(Path(scene[0][0],f.parent.name,'full.json.gz'))
            assert z['log'][0]['xyz']==ref['log'][0]['xyz'] and z['log'][0]['v']==ref['log'][0]['v']
            assert z['spec']==ref['spec']
            applied=[s['step'] for s in z['log'] if s.get('aux') and s['aux']['pre']<s['aux']['post']]
            item['advance']=min(applied)/20 if applied else None
            item['first_delta']=next((s['step']/20 for s,b in zip(z['log'],ref['log']) if abs(s['cmd'][0]-b['cmd'][0])>1e-6 or abs(s['steer'][0]-b['steer'][0])>1e-6),None)
            rows.append(item)
    a=pd.DataFrame(rows)
    a.to_csv(group+'_merge.csv',index=False)
    ref=a[a.method==scene[0][0]+'_full'].set_index('scene')
    assert len(ref)==32
    for k,g0 in a.groupby('method',sort=False):
        g=g0.set_index('scene')
        assert len(g)==len(ref) and all(g.index==ref.index)
        data=dict(method=k,n=len(g),active=int(g.advance.notna().sum()),changed=int(g.first_delta.notna().sum()),min_gap_med=float(g.ego_gap.median()),distance_med=float(g.distance.median()),distance_mean=round(float(g.distance.mean()),4),speed_min_med=float(g.min_speed.median()),off_ego=int((g.offE_area>1e-6).sum()),off_any=int((g.offAny_area>1e-6).sum()))
        for field in ['contact','ego','neighbor','ex','ey','done','strong_brake']:
            data[field]=int(g[field].sum())
            x=data['lost_'+field]=int(((ref[field]==1)&(g[field]==0)).sum())
            y=data['new_'+field]=int(((ref[field]==0)&(g[field]==1)).sum())
            data[field+'_p']=round(binomtest(x,x+y).pvalue,7) if x+y else 1.
        summary.append(data)
    s=pd.DataFrame(summary)
    print(s[['method','contact','ego','neighbor','ex','ey','done','strong_brake','off_any','changed','distance_med','speed_min_med','min_gap_med','contact_p']].to_string(index=False))
    s.to_csv(group+'_merge_table.csv',index=False)

if __name__=='__main__':
    compare()
    compare('ordinary')
