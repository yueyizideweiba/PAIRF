import pandas as pd,glob,json,os
from pathlib import Path
from tools import benchmark_risk_methods as b
from experiments.prediction.predictor_qtp import PredictorQTP
from multiprocessing import Pool
def worker(c):
    q=PredictorQTP('runs/models/qtp.pt',horizon_s=b.HORIZON,dt=b.DT,max_hist=12)
    cal=b.CF.load('runs/models/conformal_qtp.json')
    cfg=b.C.load_config()
    cfg['data']['roots']={k:str(Path(v.replace('testdata','highD_inD_exiD_rounD')).resolve()) for k,v in cfg['data']['roots'].items()}
    try:x=b.run_case(c,q,cal,cfg)
    except Exception as exc:raise RuntimeError(str(exc)) from exc
    old={v['frame']:v for v in c['rows']}
    d=[]
    for v in x['rows']:
        g=v['braking_gate'];t=v['frame']
        if t not in old:continue
        d.append([x['dataset'],x['recording'],x['ego'],t,g['probability'],g['block'],v['epsilon_used'],v['ours'],old[t]['ours'],v['phase'],old[t]['phase']])
    print(c['dataset'],c['recording'],len(d),flush=True)
    return d
if __name__=='__main__':
    raw=[c for path in sorted(glob.glob('runs/benchmark/cpool/*.json')) for c in json.load(open(path))['cases'] if len(c['rows'])>=100]
    sets=sorted(set(c['dataset'] for c in raw))
    sel=[c for ds in sets for c in sorted([r for r in raw if r['dataset']==ds],key=lambda q:(q['recording'],q['start'],q['ego']))[:3]]
    with Pool(4) as pool:out=pool.map(worker,sel)
    d=pd.DataFrame(sum(out,[]),columns='ds r e f gate_p block eps p0 old_p phase old_phase'.split())
    print(len(d),d.block.sum(),(d.p0-d.old_p).abs().max(),(d.phase!=d.old_phase).sum(),d.eps.max())
    print(pd.crosstab(d.old_phase,d.phase))
    d.to_csv(Path(__file__).resolve().parent/'study/gate_check.csv.gz',index=False)
