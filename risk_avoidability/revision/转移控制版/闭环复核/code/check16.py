"""Recompute outcomes, verify matched subsets and check PDF, Word, figures, citations and benchmark table."""
from pathlib import Path
import sys,json,subprocess,os
import pandas as pd
from verify13 import paper
from verify15 import invariants,sim,formulas
from review16 import review
from results16 import compare
V=Path(__file__).resolve().parent
D=V/'study/x15'
def audit(preview):
    for what in ['fixedf','fixedr','fixed16','check_retain16']:
        subprocess.run(['sha256sum','--quiet','-c',str(D/(what+'.sha256'))],cwd=V,check=True)
    report={k:paper(k,preview) for k in ['integrated','compact']}
    for v in [V]+([preview] if preview else []):
        for stem in ('integrated','compact'):assert not list(formulas(v/(stem+'.pdf')))
    report.update(docx_preview=bool(preview),rank=invariants(),simulation=sim())
    d=review()
    assert d.query("policy=='retain'")[['hit','induced']].values.tolist()==[[120,4],[94,18],[518,71],[173,8],[246,42]]
    report['retention']=d.query("policy=='retain'").to_dict('records')
    t,a,q=compare(False)
    x=pd.read_csv(D/'public.csv')
    common=['bg','method','n','hit','road','goal','used','steps','delta','changed','events_n']
    old=x[x.method.isin(['hybrid','field'])][common].sort_values(common[:2]).reset_index(drop=True)
    new=t[t.method.isin(['hybrid','field'])][common].sort_values(common[:2]).reset_index(drop=True)
    assert old.equals(new)
    assert len(a)==568 and not a.duplicated(['bg','j']).any()
    b=pd.concat([x,t[t.method.isin(['skipP','trigger'])]],ignore_index=True).set_index(['bg','method'])
    assert b.n.eq(284).all() and b.index.is_unique
    methods='pdm ppo conditioned_caut conditioned_normal conditioned_aggr smart hybrid solo14 noq3 single3 wide field skipP trigger'.split()
    for stem in ('integrated','compact'):
        text=(V/(stem+'.md')).read_text()
        lines=[r for r in text.split('**表 5')[1].splitlines() if r.startswith('|')][2:]
        assert len(lines)==len(methods)
        for line,m in zip(lines,methods):
            assert list(map(int,line.split('|')[2:-1]))==[b.loc[(bg,m),k] for bg in ('idm','ppo') for k in ('hit','road','goal')]
        for k in ['待核','留出地点','工况','单车最大新增质量','最近时距']:assert k not in text
        for k in ['PAIRF','522','512','0.0129','0.0156','新增邻车接触','表 5','触发','直接起步']:assert k in text
    report.update(public_runs=int(len(a)),alarmed_steps=int(a.alarms.sum()),alarmed_runs=int(a.alarms.gt(0).sum()),
            changed_steps=int(a.changed.sum()),changed_runs=int(a.changed.gt(0).sum()),P_changes=int(a.differs_skipP.sum()),table_values=2*len(methods)*6,
            trial=t.to_dict('records'),pairs=q.groupby(['bg','ref'])[['removed','added']].sum().reset_index().to_dict('records'))
    return report
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1]) if len(sys.argv)>1 else None),indent=2,ensure_ascii=False))

