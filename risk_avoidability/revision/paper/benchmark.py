"""Paired comparison of risk readouts, fixed input trajectories and delayed commands.

Run after paired_study.py --prepare and maps.py. Observed centers are evaluated
on every complete window. Spatial probes form a separate, recording-balanced
experiment. No future position enters the model scores.
"""
from types import SimpleNamespace
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import average_precision_score
from paired_study import files, tmp, cache, here, inputs, sat_margin, quadrature, expand, ts
from experiments.solver.comparison import scores, centers
from maps import overlap
import numpy as np
import pandas as pd
import pickle

out = here/'study'
methods = ('ru','ru5','fixed','conditional','centers','peak','path')
spatial = ('ru','conditional','path')


def readouts(parts):
    es, os, pred, gt, _ = zip(*parts)
    s, _ = inputs(es, os, pred)
    q = {}
    for key in ('ru','ru5','fixed','conditional'):
        a, over = scores(es,os,pred,key,diagnostics=True)
        q[key] = expand(a[...,0])
        if key == 'fixed':
            q['over'] = expand(over[...,0])
    q['check'] = expand(scores(es,os,pred,'conditional',order=64)[...,0])
    q['centers'] = expand(centers(s))
    # At each sample compute a marginal OBB score, then take the time peak
    # *after* combining neighbors. Use exactly the same 256 draws and weights.
    frame = s.transpose(0,1,3,2,4).reshape(len(es),7*75,9,1,16)
    q['peak'] = expand(quadrature(frame, [[0,0]])[...,0].reshape(len(es),7,75)).clip(0,1)
    q['path'] = expand(quadrature(s, [[0,0]])[...,0]).clip(0,1)
    q['truth'] = sat_margin(es,os,gt,ts) <= 0
    return [dict(zip(q,r)) for r in zip(*q.values())]


def observed(ds,rid,rows):
    parts = [p for e,r,pp in rows for p in pp]
    it = iter(x for j in range(0,len(parts),160) for x in readouts(parts[j:j+160]))
    frames, actions = [], []
    for e,r,pp in rows:
        vec = [next(it) for p in pp]
        data = {k:np.stack([v[k] for v in vec],0) for k in vec[0]}
        np.testing.assert_allclose(data['path'], np.moveaxis(r['pair'],-1,0),atol=2e-5)
        sat = data['truth']
        row = dict(ds=ds,r=rid,e=e,f=r['frame'],label=int(sat[:,0,0].any()),selected=r['selected'],
                   pairs=len(pp),overflow=data['over'][:,0,0].sum())
        for m in (*methods,'check'):
            x = data[m].astype(float)
            y = x.max(0) if m in ('ru','ru5') else 1-(1-x).prod(0)
            if m=='peak':
                y = y.max(-1)
            W = y.max(0)
            for k in range(4):
                row[m+str(k)] = W[k]
        frames.append(row)
        actions.append(sat)
    df = pd.DataFrame(frames)
    slots = np.sort(df.selected.values[df.selected>0])
    log = []
    for m in (*methods,'guard'):
        a = df.selected.to_numpy().copy()
        if m!='guard':
            W = df[[m+str(i) for i in range(4)]].values
            i,j = linear_sum_assignment((W[:,slots]-W[:,0:1]).T)
            a[:] = 0
            a[j] = slots[i]
        assert np.array_equal(np.sort(a[a>0]), slots)
        for z,(sat,k) in enumerate(zip(actions,a)):
            h = sat[:,:,k].any()
            b = sat[:,:,0].any()
            log.append((ds,rid,rows[z][0],rows[z][1]['frame'],m,k,h,b and not h,h and not b,
                        (sat[:,:,k]>sat[:,:,0]).any()))
    return df, log


def replay_grid(parts,R,g):
    """Union of recorded boxes hit by a translated, straight constant-speed ego."""
    result = np.zeros(len(g),bool)
    for e,o,_,gt,_ in parts:
        w,_,l = np.array(e.dimensions)/2
        b,_,a = np.array(o.dimensions)/2
        p = (gt[:,:2]-e.position)@R
        p[:,0] -= np.linalg.norm(e.velocity)*ts
        c,s = (np.stack([np.sin(gt[:,2]),np.cos(gt[:,2])],1)@R).T
        C,S = abs(c),abs(s)
        for j in range(0,len(g),2048):
            u = g[j:j+2048]
            x = p[:,0]-u[:,0:1]
            y = p[:,1]-u[:,1:2]
            h = ((abs(x)<=l+a*C+b*S)&(abs(y)<=w+a*S+b*C)&
                 (abs(c*x+s*y)<=a+l*C+w*S)&(abs(s*x-c*y)<=b+l*S+w*C))
            result[j:j+len(u)] |= h.any(1)
    return result


def grid_values(parts,g,previous=None):
    es,os,pr,gt,_ = zip(*parts)
    s,R = inputs(es,os,pr)
    c = SimpleNamespace(obj=es[0],center=np.array(es[0].position),cur=dict(enumerate(os)),ids=range(len(os)))
    mask = overlap(c,R[0],g)
    answer = replay_grid(parts,R[0],g)
    zero = np.argmin((g*g).sum(-1))
    assert np.linalg.norm(g[zero])<1e-5
    assert answer[zero]==(sat_margin(es,os,gt,ts)[:,0,0]<=0).any()
    ru = scores(es,os,pr,'ru',g,hold=True)[:,0].max(0)
    glr = 1-(1-scores(es,os,pr,'conditional',g,hold=True)[:,0]).prod(0)
    if previous is None:
        path = 1-(1-quadrature(s[:,:1],g)[:,0].clip(0,1)).prod(0)
    else:
        np.testing.assert_array_equal(previous['mask'].ravel(),mask)
        path = previous['scores'][1].ravel()
    return mask,answer,np.stack((ru,glr,path))


def measure(y,s):
    # Fractional assignment at a tied cutoff, no tie-breaking by pixel index.
    k = .1*len(s)
    v = np.partition(s,-int(np.ceil(k)))[-int(np.ceil(k))]
    sel = s>v
    hits = y[sel].sum()+y[s==v].sum()*(k-sel.sum())/(s==v).sum()
    return average_precision_score(y,s), hits/y.sum()


def probe(ds,rid,rows):
    # Midpoints of five equal-count strata in chronological order, with ego ID ties.
    ordered = sorted(rows,key=lambda t:(t[1]['frame'],t[0]))
    n = min(5,len(rows))
    g = np.stack(np.meshgrid(np.arange(-30,31),np.arange(-12,13)),-1).reshape(-1,2)
    for ix in ((np.arange(n)+.5)*len(rows)/n).astype(int):
        e,r,pp = ordered[ix]
        mask,y,v = grid_values(pp,g)
        yy = y[~mask]
        row = dict(ds=ds,r=rid,e=e,f=r['frame'],free=len(yy),positives=yy.sum())
        for m,s in zip(spatial,v):
            ap,rc = measure(yy,s[~mask]) if yy.any() and not yy.all() else (np.nan,np.nan)
            row[m+'_ap'],row[m+'_recall'] = ap,rc
        yield row


def figure_input():
    from art import data
    for name in ('inD','rounD','highD','exiD'):
        c = data(name)
        parts = []
        for i in c.ids:
            gt = np.array([(*c.tr[i][j].position,c.tr[i][j].yaw) for j in range(c.f+1,c.f+76)])
            parts.append((c.obj,c.cur[i],c.pred[i],gt,None))
        x,y = np.meshgrid(c.field['x'],c.field['z'])
        R = inputs(*list(zip(*parts))[:3],steps=15)[1][0]
        g = (np.stack([x,y],-1).reshape(-1,2)-c.center)@R
        mask,answer,v = grid_values(parts,g,c.field)
        print(name,c.rid,c.f,v[:,np.argmin((g*g).sum(1))],flush=True)
        np.savez_compressed(cache/('benchmark_'+name+'.npz'),truth=answer.reshape(x.shape),
                            scores=v.reshape(-1,*x.shape),mask=mask.reshape(x.shape))


if __name__=='__main__':
    frames,log,maps = [],[],[]
    for p in files():
        ds,rid,rows = pickle.loads((tmp/p.stem).read_bytes())
        if not rows:
            continue
        df,l = observed(ds,rid,rows)
        frames.append(df)
        log.extend(l)
        maps.extend(probe(ds,rid,rows))
        print(ds,rid,len(df),df.label.sum(),len(maps),flush=True)
    records = pd.concat(frames,ignore_index=True)
    assert len(records)==13125 and records.label.sum()==672
    records.to_csv(out/'benchmark.csv.gz',index=False)
    pd.DataFrame(maps).to_csv(out/'spatial.csv',index=False)
    q = pd.DataFrame(log,columns='ds r e f method a either saved induced new_actor'.split())
    print(q.groupby('method')[['either','saved','induced','new_actor']].sum())
    q.to_csv(out/'matched.csv.gz',index=False)
    figure_input()
