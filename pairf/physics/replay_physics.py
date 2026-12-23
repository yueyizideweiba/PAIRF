"""Reproduce the physical action screen and reselection on archived PAIRF proposals."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from capability import BRAKE, LATERAL, COMMAND, envelopes, choose, plan

HERE = Path(__file__).resolve().parent


def load(inputs, speeds):
    speed = pd.read_csv(speeds, float_precision='round_trip')
    cases = []
    for stem in ['main', 'extra']:
        x = pd.read_csv(inputs / (stem+'.csv.gz'))
        v = speed[speed.part == stem]
        np.testing.assert_array_equal(v.row, np.arange(len(v)))
        np.testing.assert_array_equal(x.recording, v.recording.repeat(20))
        assert (x.action.to_numpy().reshape(-1,20) == np.arange(20)).all()
        for col in ['road','hit','new']:
            assert x[col].dtype == bool
        keys = x.iloc[::20]
        for name, mask in ([('primary', ~keys.site), ('site', keys.site)]
                           if stem == 'main' else [('extra', True)]):
            keep = np.asarray(mask & keys.road)
            values = {col: x[col].values.reshape(-1,20)[keep]
                      for col in ['road','hit','new','w','wp','h','hp']}
            cases.append((name, v[keep].reset_index(drop=True), values))
    assert [len(s) for _,s,_ in cases] == [8954,1134,1153]
    return cases


def same_count(s, locked, valid, w):
    fixed = locked.copy()
    for _, g in s.groupby('recording'):
        idx = g.index.to_numpy()
        slots = locked[idx]
        costs = np.where(valid[idx], w[idx], 1.e6)[:,slots]
        row, col = linear_sum_assignment(costs)
        assert (costs[row,col] < 2).all()
        fixed[idx[row]] = slots[col]
    return fixed


def bootstrap(rec, ref, selected):
    diff = np.asarray(ref, int) - np.asarray(selected, int)
    net = pd.Series(diff).groupby(rec).sum().to_numpy()
    rng = np.random.default_rng(98344)
    reps = rng.choice(net, size=(20000, len(net))).sum(1)
    lo, hi = np.quantile(reps, [.025,.975])
    signs = binomtest(sum(net > 0), sum(net != 0)).pvalue if any(net != 0) else np.nan
    return dict(reference_only=(diff>0).sum(), full_only=(diff<0).sum(), net=diff.sum(),
                better_recordings=(net>0).sum(), worse_recordings=(net<0).sum(),
                same_recordings=(net==0).sum(), ci_low=lo, ci_high=hi, p_sign=signs)


def run(inputs, speeds, out, loader=load):
    tables = {k: [] for k in ['methods','paired','friction','budget','decisions','controls','precision','pairs_changed']}
    baseline = pd.read_csv(inputs.parent / 'replay.csv') if (inputs.parent / 'replay.csv').exists() and loader is load else None
    for group, s, x in loader(inputs, speeds):
        print(group, len(s), flush=True)
        road, hit, new = [x[k] for k in ['road','hit','new']]
        w, wp, h, hp = [x[k] for k in ['w','wp','h','hp']]
        F, H = .5*(w+wp), .5*(h+hp)
        i = np.arange(len(s))
        d = envelopes(s.speed)
        assert d.screen()[0].all()
        fine = envelopes(s.speed, intervals=300)
        dif = d.combined - fine.combined
        assert dif.min() > -1.e-10
        assert (d.longitudinal - fine.longitudinal).min() > -1.e-10
        assert (d.lateral - fine.lateral).min() > -1.e-10
        for mu in [.72,.65,.60,.50,.45,.40,.35,.30]:
            base = choose(F, H, road, d, mu=mu)
            refined = choose(F, H, road, fine, mu=mu)
            assert not (base.feasible & ~refined.feasible).any()
            tables['precision'].append(dict(group=group, mu=mu, max_bound_gap=dif.max(),
                  fine_extra=(refined.feasible & ~base.feasible).sum(),
                  changed=(base.selected!=refined.selected).sum(), hits40=hit[i,base.selected].sum(),
                  hits10=hit[i,refined.selected].sum()))
        selected = {}
        for variant, util in [('archived', False), ('physical', True)]:
            def run_one(mask=True, **kwargs):
                return choose(F, H, road & mask, d, use_utilization=util, **kwargs)
            full = run_one()
            y = full.selected
            if util:
                np.testing.assert_array_equal(y, plan(s.speed,road,w,wp,h,hp).selected)
            selected[variant] = full
            strategies = {
                'hold': np.zeros(len(s), dtype=int),
                'brake': run_one(LATERAL==0).selected,
                'steer': run_one(BRAKE==0).selected,
                'exclusive': run_one((LATERAL==0)|(BRAKE==0)).selected,
                'loose': run_one(cap=False).selected,
                'noH': full.reference,
                'PAIRF': y,
                'same-count': same_count(s, y, full.feasible, w)}
            assert (F[i,y] <= F[i,full.reference]).all()
            assert (full.D_e <= full.D_c).all()
            assert (full.D_c <= F[:,0]).all()
            for name, a in strategies.items():
                assert full.feasible[i,a].all()
                result = dict(group=group, variant=variant, method=name, n=len(s),
                        hit=hit[i,a].sum(), new=new[i,a].sum(), changed_vs_noH=(a!=full.reference).sum(),
                        interventions=(a!=0).sum(), mixed=((BRAKE[a]>0)&(LATERAL[a]!=0)).sum(),
                        net_from_full=hit[i,a].sum()-hit[i,y].sum())
                tables['methods'].append(result)
                if not util and baseline is not None:
                    old = baseline.query('group==@group & method==@name').iloc[0]
                    assert all(old[c] == result[c] for c in ['n','hit','new','changed_vs_noH'])
                tables['paired'].append(dict(group=group,variant=variant,method=name,
                              **bootstrap(s.recording,hit[i,a],hit[i,y])))
        original = selected['archived'].selected
        current = selected['physical'].selected
        tables['paired'].append(dict(group=group,variant='physical',method='archived',
                         **bootstrap(s.recording,hit[i,original],hit[i,current])))
        for idx in np.flatnonzero((original!=current)|(current!=full.reference)):
            for role, act in [('archived',original[idx]),('reference',full.reference[idx]),
                              ('selected',current[idx])]:
                rho=full.utilization[idx,act]
                price=.008*COMMAND[act]
                tables['pairs_changed'].append(dict(group=group, recording=s.recording[idx], row=s.row[idx],
                    role=role, action=act, brake=BRAKE[act], lat=LATERAL[act], F=F[idx,act],
                    H=H[idx,act], rho=rho, F_command=F[idx,act]+price, F_with_usage=F[idx,act]+price+.008*rho**2,
                    hit=hit[idx,act], new=new[idx,act], grade=full.grade[idx]))
        for eps in [.01,.025,.05,.075,.10]:
            for coefficient in [.0,.004,.008,.012,.016]:
                policy = choose(F, H, road, d, eps=eps, coefficient=coefficient)
                a = policy.selected
                tables['budget'].append(dict(group={'primary':'main','site':'held','extra':'extra'}[group],
                    n=len(s), budget=eps, cost=coefficient, model='locked', changed=(a!=0).sum(),
                    hits=hit[i,a].sum(), new=new[i,a].sum(), reselect=(a!=policy.reference).sum(),
                    turn=(LATERAL[a]!=0).sum(), combo=((BRAKE[a]>0)&(LATERAL[a]!=0)).sum()))
        for bx, ly, levels in [(6.,3.5,[.85,.72,.7,.65,.6,.55,.5,.45,.4,.35,.3,.25,.2]),
                               (4.,2.5,[.72,.5,.35])]:
            last = None
            for mu in levels:
                for util in [False, True]:
                    policy = choose(F,H,road,d,mu=mu,brake_cap=bx,lateral_cap=ly,use_utilization=util)
                    a = policy.selected
                    ok, rho = policy.feasible, policy.utilization
                    assert ok[i,a].all() and (F[i,a] <= F[i,policy.reference]).all()
                    if last is not None:
                        assert not (ok & ~last.feasible).any()
                        assert (policy.grade >= last.grade).all()
                    last = policy
                    counts = np.bincount(policy.grade, minlength=4)
                    intervened = a!=0
                    idx = i[intervened]
                    act = a[intervened]
                    occ = rho[idx,act]
                    by_hard = choose(F,H,road,d,mu=mu,brake_cap=bx,lateral_cap=ly,use_utilization=False)
                    simple = np.hypot(BRAKE,LATERAL) <= 9.81*mu
                    result = dict(group=group, n=len(s), mu=mu, bx=bx, ly=ly,
                      cost='utilization' if util else 'command', road_count=road.sum(),
                      feasible_count=ok.sum(), per_origin=ok.sum(axis=1).mean(),
                      rejected=(road & ~ok).sum(), feasible_exceeding_nominal=(ok & ~simple).sum(),
                      archived_invalid=(~ok[i,original]).sum(), invalid_at_mu=(~ok[i,current]).sum(),
                      chosen_invalid=(~ok[i,a]).sum(), archived_changed=(a!=original).sum(),
                      changed_vs_hard=(a!=by_hard.selected).sum(), changed_vs_noH=(a!=policy.reference).sum(),
                      hit=hit[i,a].sum(), new=new[i,a].sum(), interventions=intervened.sum(),
                      combo=((BRAKE[a]>0)&(LATERAL[a]!=0)).sum(), max_rho=rho[i,a].max(),
                      mean_rho_intervened=occ.mean() if len(occ) else 0.,
                      integral_rho=rho[i,a].sum(), over_90=(rho[i,a]>.9).sum(),
                      hit_removed_vs_hard=(hit[i,by_hard.selected] & ~hit[i,a]).sum(),
                      hit_added_vs_hard=(~hit[i,by_hard.selected] & hit[i,a]).sum(),
                      grade0=counts[0],grade1=counts[1],grade2=counts[2],grade3=counts[3])
                    tables['friction'].append(result)
                    if util and bx==6. and mu in [.72,.65,.50,.40,.30]:
                        detail = s[['row','recording']].assign(group=group,mu=mu,
                          archived=original, no_cost=by_hard.selected, reference=policy.reference,
                          selected=a, grade=policy.grade, feasible=ok.sum(axis=1), rho=rho[i,a],
                          rho_archived=rho[i,original], F=F[i,a], H=H[i,a], hit=hit[i,a], new=new[i,a],
                          added_vs_archived=~hit[i,original] & hit[i,a],
                          removed_vs_archived=hit[i,original] & ~hit[i,a])
                        tables['decisions'].append(detail)
                        for j in range(20):
                            tables['controls'].append(dict(group=group, mu=mu, action=j,
                                brake=BRAKE[j],lat=LATERAL[j],feasible=ok[:,j].sum(),
                                road=road[:,j].sum(),selected=(a==j).sum(),
                                mean_rho=rho[:,j].mean(),max_rho=rho[:,j].max()))
    for k, rows in tables.items():
        if k == 'decisions':
            pd.concat(rows, ignore_index=True).to_csv(out/(k+'.csv.gz'),index=False,
                               compression=dict(method='gzip',mtime=0))
        else:
            pd.DataFrame(rows).to_csv(out/(k+'.csv'), index=False)
    print(pd.DataFrame(tables['methods']).query('variant=="physical"').to_string(index=False))
    print(pd.DataFrame(tables['friction']).query('mu in [0.72,0.65,0.5,0.4,0.3] & cost=="utilization"').to_string(index=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('inputs', type=Path, help='Path to audit/method/inputs')
    p.add_argument('--out', type=Path, default=Path.cwd())
    p.add_argument('--speeds', type=Path, default=HERE/'initial_speed.csv.gz')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run(args.inputs, args.speeds, args.out)
