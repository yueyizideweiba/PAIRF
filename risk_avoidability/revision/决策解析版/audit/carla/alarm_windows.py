"""Reconcile each trigger and paired horizon with the per-role DeepAccident output."""
from pathlib import Path
import argparse
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    a=p.parse_args();root=a.source/'crash'/'deepaccident'
    def tables(name):return pd.concat([pd.read_csv(d/(name+'.csv')) for d in [root,root/'third']],ignore_index=True)
    z=tables('direction'); prop=tables('direction_choices')
    r=tables('roles').query("reason=='included'");w=tables('warnings')
    keys=['split','uid','eid','role']
    assert not r.duplicated(keys).any() and not z.duplicated(keys+['strategy','wait']).any()
    assert len(z)==21*len(r) and len(z.query("strategy=='record'"))==3*len(r)
    assert w['t'].sub(w.alarm).eq(w.wait).all()
    assert not w.duplicated(keys+['t','threat']).any()
    gaps=w.groupby(keys+['threat','alarm']).wait.agg(['min','max','size'])
    assert (gaps['min']==0).all() and gaps['max'].add(1).eq(gaps['size']).all()
    events=w[w.wait.isin([4,7,11])].sort_values(['t','ttc','threat']).drop_duplicates(keys+['wait'])
    main=z[z.strategy=='record'].merge(r[keys+['first_contact']],on=keys,validate='m:1')
    main=main.merge(events[keys+['wait','t','threat','alarm']],on=keys+['wait'],how='left',suffixes=('','_w'),validate='1:1')
    for i,j in [('execute','t'),('alarm','alarm_w'),('threat','threat_w')]:
        assert main[i].fillna(-1).eq(main[j].fillna(-1)).all()
    assert (main['until']==(main.execute.fillna(main['last'])+30).clip(upper=main['last'])).all()
    main['outside']=(main.first_contact>main['until']).astype(int)
    assert main['at'].fillna(-1).eq(main.first_contact.where(main.outside==0).fillna(-1)).all()
    for c in ['execute','until','alarm','last']:
        assert z.groupby(keys+['wait'])[c].nunique(dropna=False).eq(1).all()
    active=z[z.active==1].merge(prop,on=keys+['wait','index'],suffixes=('','_c'),validate='m:1')
    assert active.direction.eq(1).all() and len(active)==int(z.active.sum())
    for c in ('b','lat','object','at','hit'):
        assert active[c].fillna(-1).eq(active[c+'_c'].fillna(-1)).all()
    idle=z[z.active==0].merge(main,on=keys+['wait'],suffixes=('','_base'),validate='m:1')
    for c in ('object','at','hit'):
        assert idle[c].fillna(-1).eq(idle[c+'_base'].fillna(-1)).all()
    diff=z.pivot(index=keys+['wait'],columns='strategy',values=['hit','index'])
    changed=(diff['index'].direct.clip(lower=0)!=diff['index'].protected.clip(lower=0))
    main['last_alarm']=(main.execute==main['last']).astype(int)
    for w0 in (4,7,11):
        print('delay',w0/10,'roles',len(r),'eligible',main.query('wait==@w0').execute.notna().sum(),'later_than_end',main.query('wait==@w0').outside.sum(),'final_tick',main.query('wait==@w0').last_alarm.sum(),'direct_vs_protected',changed[changed.index.get_level_values('wait')==w0].sum())
    cols=keys+['wait','alarm','execute','threat','until','last','first_contact','outside','last_alarm']
    main[cols].sort_values(keys+['wait']).to_csv(a.out/'deep_windows.csv',index=False)
if __name__=='__main__':main()
