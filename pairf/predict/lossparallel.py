"""Resume the work from lossstudy.py with one worker per seed and merge the results."""
from lossstudy import *
if __name__ == '__main__':
    import sys
    shards=[out/f'loss_{s}.part' for s in (37,41,53)]
    if sys.argv[1]=='merge':
        t=pd.concat([pd.read_csv(p) for p in shards],ignore_index=True)
        assert len(t)==(1+9*48)*3 and t.groupby(['mode','seed']).ngroups==30 and not t.duplicated(['mode','seed','epoch']).any()
        t.to_csv(out/'loss_history.csv',index=False)
        t.loc[t.groupby(['mode','seed']).objective.idxmin()].to_csv(out/'loss_best.csv',index=False)
    else:
        s=int(sys.argv[1]); part=out/f'loss_{s}.part'
        train,val=map(data,['train','val'])
        old=part if part.exists() else out/'loss_history.csv'
        rows=pd.read_csv(old).query('seed==@s').to_dict('records') if old.exists() else []
        for k,mode in enumerate(['noaux','nowidth','norank','nomiss','equal','default','aux2','width2','rank2','miss2']):
            if sum(q['mode']==mode for q in rows)==(1 if k==5 else 48): continue
            rows=[q for q in rows if q['mode']!=mode]+run_one(k,s,train,val)
            pd.DataFrame(rows).to_csv(part,index=False)
            print(s,mode,flush=True)
