"""Audit all six-vehicle logs independently and compute matched, stratified contrasts.

Run from closed/. This program reads raw trajectories plus per-batch reports. Historical
strategies are excluded. Strata are (batch, scenario family); inferences are descriptive.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

CONFIG = [('runs', 'cases.json', 'report'), ('confirmation', 'confirm.json', 'confirm_report'),
          ('third', 'third.json', 'third_report')]
METHODS = 'joint late fixed route nocap nop direct trigger'.split()
FLAGS = ['ego', 'contact', 'neighbor', 'ego_first', 'peer_first', 'done', 'strong_brake', 'later']
NBOOT = 20000
SEED = 4102


def require(test, detail):
    if not test: raise ValueError(detail)


def read(path, spec, method):
    payload = path.read_bytes()
    raw = json.loads(gzip.decompress(payload))
    require(raw['spec'] == spec and method == raw['mode'], f'{path} configuration differs')
    labels = list(raw['actors'].values())
    require(labels == list('EXYABC'), f'{path} actor labels')
    log = raw['log']
    start = log[0]['frame']
    require(len(log) == 136 == spec['steps']+1 and
            all(r['frame'] == start+i and r['step'] == i for i, r in enumerate(log)), f'{path} frames')
    xyz = np.asarray([r['xyz'] for r in log])
    require(xyz.shape == (136, 6, 8) and np.isfinite(xyz).all(), f'{path} states')
    pairs = {}
    for frame, a, b, impulse in raw['collisions']:
        require(a in labels and b in labels and a != b and 0 < frame-start <= 135 and
                np.isfinite(impulse), f'{path} unexpected collision {frame} {a} {b}')
        key = ''.join(sorted((a,b)))
        pairs[key] = min(pairs.get(key,136), frame-start)
    stop = min(pairs.values(), default=136)
    speed = np.linalg.norm(xyz[:stop,0,4:6], axis=-1)
    max_decel = max((x-y)/.5 for x, y in zip(speed, speed[10:]))
    passed = max(r['pos'][0] for r in log)-log[0]['pos'][0] >= 45.
    first = [p for p in pairs if pairs[p] == stop]
    data = dict(sha256=hashlib.sha256(payload).hexdigest(), ego=any('E' in p for p in pairs),
                neighbor=any('E' not in p for p in pairs), contact=bool(pairs),
                ego_first=any('E' in p for p in first), peer_first=any('E' not in p for p in first),
                done=passed and not pairs, strong_brake=max_decel>=4,
                later=any(t>stop for t in pairs.values()))
    return log, xyz, stop, {k:int(v) if k in FLAGS else v for k,v in data.items()}


def forecast(log, xyz, stop):
    for i in range(0, stop-40, 5):
        truth = xyz[i+40,1:,:2]
        preds = {k:np.asarray(log[i]['info']['xy_'+k])[2] for k in ['fixed','joint','axis','route']}
        change = np.linalg.norm(preds['joint']-preds['fixed'], axis=-1)
        for j,name in enumerate('XYABC'):
            yield dict(step=i, role=name, responsive=int(change[j]>.05),
                       **{k: np.linalg.norm(p[j]-truth[j]) for k,p in preds.items()})


def lateral(velocity):
    # Absolute 2D determinant divided by the mean velocity norm.
    v, u = velocity[5:], velocity[:-5]
    return np.max(np.abs(u[:,0]*v[:,1]-u[:,1]*v[:,0]) /
                  (.25*np.maximum(np.linalg.norm((v+u)/2., axis=1), 1e-12)))


def audit(base):
    runs, errors, accel, switches = [], [], [], []
    observed = set()
    for batch, cfg, report in CONFIG:
        ds = base/report
        cases = json.loads(Path(cfg).read_text())
        require(len(cases)==32, cfg)
        files = {Path(batch)/s/(m+'.json.gz') for s in cases for m in METHODS}
        require(set(Path(batch).rglob('*.gz'))==files, batch+' log inventory')
        result = pd.read_csv(ds/'records.csv').set_index(['scene','strategy'])
        require(result.index.is_unique and len(result.loc[result.index.get_level_values(1).isin(METHODS)])==256,report)
        transitions = pd.read_csv(ds/'transitions.csv')
        transitions = transitions[transitions.ref.isin(METHODS)]
        require(len(transitions)==224 and transitions.initial_match.eq(1).all() and
                transitions.unexplained_state.eq(0).all(), report+' control timing')
        switches.append(transitions.assign(batch=batch))
        for scene, candidate in sorted(cases.items()):
            encoded = json.dumps(candidate,sort_keys=True)
            require(encoded not in observed, 'Duplicate scenario '+scene)
            observed.add(encoded)
            key = dict(batch=batch, family=scene.rstrip('0123456789'), scene=scene)
            v = {}
            for method in METHODS:
                log, xyz, stop, values = read(Path(batch)/scene/(method+'.json.gz'),candidate,method)
                if method=='joint':
                    initial = xyz[0]
                    errors.extend({**key, **row} for row in forecast(log,xyz,stop))
                require(np.array_equal(initial, xyz[0]), f'{key} initial states')
                rec = result.loc[scene, method]
                for k,val in values.items():
                    require(rec[k] == val, f'{key} {method} {k} {rec[k]} vs {val}')
                runs.append({**key,'method':method,**values})
                if method in ('nocap','joint'): v[method]=xyz[:stop,0,4:6]
            n = min(map(len,v.values()))
            for k,vel in v.items():
                m = lateral(vel[:n])
                accel.append({**key,'method':k,'frames':n,'lat_max':m,'above_35':int(m>3.5)})
        test = pd.DataFrame(errors).query("batch==@batch").sort_values(['scene','step','role'])
        ext = pd.read_csv(ds/'forecast_rows.csv.gz').query('horizon==2').sort_values(['scene','step','role'])
        np.testing.assert_array_equal(test[['scene','step','role','responsive']].values,
                                      ext[['scene','step','role','responsive']].values)
        cols = ['route','axis','fixed','joint']
        np.testing.assert_allclose(test[cols],ext[cols],atol=1e-10,rtol=0.)
        source = ds/'actuation_records.csv'
        if not source.exists(): source = base/'actuation'/'actuation_records.csv'
        cond = "batch==@batch and sample=='common' and seconds==.25"
        ext = pd.read_csv(source).query(cond).set_index(['scene','method']).sort_index()
        test = pd.DataFrame(accel).query('batch==@batch').set_index(['scene','method']).sort_index()
        require(test.index.equals(ext.index), batch+' acceleration cases')
        np.testing.assert_allclose(test[['frames','lat_max','above_35']],ext[['frames','lat_max','above_35']],
                                   atol=1e-9,rtol=0.)
    return pd.DataFrame(runs), pd.DataFrame(errors), pd.DataFrame(accel), pd.concat(switches)


def summarize(data, err, accel, changes, out):
    out.mkdir(parents=True,exist_ok=True)
    def save(d, filename):
        d.to_csv(out/(filename+'.csv'),index=False)
    save(data,'episodes')
    save(accel,'lateral025')
    save(changes,'transitions')
    save(changes.groupby('ref')[['changed_before_hit','unexplained_state','replaced']].sum().reset_index(),'switches')
    save(data.groupby(['family','method'])[FLAGS].sum().reset_index(),'outcomes_family')
    totals, matches, forecasts = [], [], []
    index = ['batch','family','scene']
    for scope, batches in [(b,[b]) for b,_,__ in CONFIG]+[('pooled',[b for b,_,__ in CONFIG])]:
        a, e, c = [x[x.batch.isin(batches)] for x in [data,err,accel]]
        keys = a[index].drop_duplicates().set_index(index).sort_index().index
        rand = np.random.default_rng(SEED)
        groups = np.arange(len(keys)).reshape(-1,8)
        for part in groups: require(len(set(keys[i][:2] for i in part))==1,'stratum')
        ix = np.hstack([rand.choice(part,size=(NBOOT,8)) for part in groups])
        weights = np.zeros((NBOOT,len(keys)),dtype=np.int16)
        np.add.at(weights,(np.arange(NBOOT)[:,None],ix),1)
        for method in METHODS:
            row = a[a.method==method]
            totals.append(dict(scope=scope,method=method,n=len(row),**row[FLAGS].sum().to_dict()))
        for metric in FLAGS+['above_35']:
            frame = c if metric=='above_35' else a
            counts = frame.pivot(index=index, columns='method', values=metric).loc[keys]
            for ref in counts.columns.drop('joint'):
                delta = counts.joint-counts[ref]
                low,high = np.quantile(weights@delta.to_numpy(),[.025,.975])
                lost,added = int((delta<0).sum()),int((delta>0).sum())
                pval=binomtest(lost,lost+added).pvalue if lost+added else 1.
                matches.append(dict(scope=scope,ref=ref,metric=metric,n=len(delta),
                                    baseline=counts[ref].sum(),joint=counts.joint.sum(),
                                    removed=lost,added=added,delta=added-lost,lower=low,upper=high,p=pval))
        for selector, sub in [('all',e),('responsive',e[e.responsive==1])]:
            metrics = ['route','axis','fixed','joint']
            se = sub.groupby(index)[metrics].sum().reindex(keys,fill_value=0.)
            nn = sub.groupby(index).size().reindex(keys,fill_value=0)
            total = weights@nn.to_numpy()
            delta = (weights@(se.joint-se.fixed).to_numpy())[total>0]/total[total>0]
            low,high = np.quantile(delta,[.025,.975])
            forecasts.append(dict(scope=scope,subset=selector,episodes=(nn>0).sum(),n=len(sub),
                                  **sub[metrics].mean().to_dict(),
                                  difference=(sub.joint-sub.fixed).mean(),lower=low,upper=high,valid=len(delta)))
    for name, rows in [('outcomes',totals),('paired',matches),('forecast2',forecasts)]:
        d=pd.DataFrame(rows)
        save(d,name)
        print(d.query("scope=='pooled'").round(6).to_string(index=False))
    print('Independent checks passed on 768 logs and 672 intervention comparisons.')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--base',default=Path('.'),type=Path,help='Root containing all three per-batch report directories')
    p.add_argument('--out',default=Path('summary'),type=Path)
    args=p.parse_args()
    summarize(*audit(args.base),args.out)
