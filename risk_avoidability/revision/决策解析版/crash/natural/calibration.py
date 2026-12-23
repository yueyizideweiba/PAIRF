"""Independent follower model checking. Only the two-second prefix ranks parameters.

The recorded ego is replayed during validation. The 48 response hypotheses
are never part of the planner observation.
"""
import numpy as np
import pandas as pd
from replay import save
from response import run_case,events,configs

def run():
    outcomes=pd.read_csv('response.csv')
    pilot=outcomes[(outcomes['mode']=='driver') & outcomes.warm & ~outcomes.backup]
    grid=[]
    for e,q in events()[0].items():
        prefix=q[q.t<=0].copy()
        prefix['t'] += 2.
        assert prefix.t.iat[0]==0 and prefix.t.iat[-1]==2.
        for i,config in enumerate(configs()):
            score,tr=run_case(prefix,config,.7,'driver',False,False,0.)
            grid.append(dict(event=e,config=i,prefix_gap=score['rear_gap_mae'],prefix_speed=score['rear_speed_mae']))
    ranked=pd.DataFrame(grid).merge(pilot[['event','config','rear_gap_mae','rear_speed_mae']],on=['event','config'],validate='one_to_one')
    ranked['prefix_rank']=ranked.groupby('event').prefix_gap.rank(method='first')
    ranked['best_quartile']=ranked.prefix_rank<=12.
    save(ranked,'calibration')
    for e,q in ranked.groupby('event'):
        picked=q[q.best_quartile]
        print(e,'median speed and gap MAE, retained vs full grid')
        for d in [picked,q]:
            print(len(d),d[['prefix_speed','prefix_gap','rear_speed_mae','rear_gap_mae']].median().round(3).values)
    comparison=outcomes[outcomes.warm & (outcomes['mode']!='driver')].merge(
        ranked[['event','config','best_quartile']],on=['event','config'],validate='many_to_one')
    compact=comparison[comparison.best_quartile].groupby(['event','mode','delay','backup']).agg(
        count=('config','size'),overlap=('overlap','sum'),min_rear=('min_rear','min'),min_front=('min_front','min'))
    print(compact.round(3).to_string())
    save(compact.reset_index(),'calibration_results')

if __name__=='__main__':
    run()
