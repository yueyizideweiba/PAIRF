"""Paired delay evaluation for a finite set of longitudinal interventions."""
import numpy as np

ACTIONS = np.array([0.,2.,4.,6.])
DELAYS = np.array([.7,1.1])


def longitudinal(speed,times,braking=ACTIONS,delays=DELAYS,jerk=20.):
    """Exact distance under delayed linear brake ramp, plateau and full stop.
    Axes: vehicle, delay, action, time. Speed is never allowed to go negative.
    """
    v=np.asarray(speed,dtype=float)[:,None,None,None]
    t=np.asarray(times,dtype=float)[None,None,None,:]
    a=np.asarray(braking,dtype=float)[None,None,:,None]
    d=np.asarray(delays,dtype=float)[None,:,None,None]
    if jerk<=0 or np.any(v<0) or np.any(a<0) or np.any(d<0) or np.any(t<0):
        raise ValueError('Invalid physical parameters')
    ramp=np.minimum(a/jerk,np.sqrt(2*v/jerk))
    r=np.minimum(np.maximum(t-d,0),ramp)
    rem=np.maximum(v-.5*jerk*ramp**2,0)
    plateau=np.minimum(np.maximum(t-d-ramp,0),rem/np.maximum(a,1e-12))
    return v*np.minimum(t,d)+v*r-jerk*r**3/6+rem*plateau-.5*a*plateau**2


def choose(per_agent,budget=.05,transfer=.02,*,added=None):
    """Array [delay, action, agent]. Keep is column zero. Return alternatives for audit."""
    x=np.asarray(per_agent,dtype=float)
    if x.ndim!=3 or not x.size or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError('Expected nonempty finite delay/action/participant scores in [0,1]')
    if not 0<=budget<=1 or not 0<=transfer<=1:
        raise ValueError("Expected budget and transfer limit in [0,1]")
    risk=1-np.prod(1-x,axis=-1)
    harm=(x-x[:,:1]).max(axis=(0,2))
    if added is not None:
        h=np.asarray(added,dtype=float)
        if (h.shape!=x.shape or not np.isfinite(h).all() or np.any(h[:,:1]!=0)
            or np.any(h<np.maximum(0,x-x[:,:1])-1e-6)
            or np.any(h>np.minimum(x,1-x[:,:1])+1e-6)):
            raise ValueError("Inconsistent within-draw transition mass")
        harm=h.max(axis=(0,2))
    worst=risk.max(0)
    feasible=(worst<=budget)&(harm<=transfer)
    # Prefer the least severe maneuver satisfying the budget. If none exists,
    # minimize worst score subject to the same participant transfer guard.
    selected=int(feasible.argmax() if feasible.any() else np.where(harm<=transfer,worst,np.inf).argmin())
    return dict(risk=risk,transfer=harm,feasible=feasible,selected=selected,
                nominal=int(risk[0].argmin()),minimax=int(worst.argmin()),
                unguarded=int((worst<=budget).argmax() if worst.min()<=budget else worst.argmin()))


def solve_block_approximation(ctx,batches,budget=.05,transfer=.02):
    """Use only calibrated 3 s participant forecasts, no future labels or legacy phases."""
    from .analytic_contact import mode_contact_probability, unknown_contact_probability
    from .primitives import pose_from_xz_yaw
    if hasattr(ctx,'future_ground_truth') or not batches or ctx.ego_id in batches:
        raise ValueError('Expected OnlineContext and nonempty neighbor forecasts')
    ego=ctx.tracks[ctx.ego_id][ctx.frame]
    v=np.linalg.norm(ego.velocity)
    yaw=np.arctan2(*ego.velocity) if v>1e-6 else ego.yaw
    fw=np.array([np.sin(yaw),np.cos(yaw)])
    paths=ego.position+longitudinal([v],np.arange(1,16)*.2)[0,...,None]*fw
    ids=sorted(batches)
    pair=np.zeros((len(DELAYS),len(ACTIONS),len(ids)))
    for d,a in np.ndindex(pair.shape[:2]):
        poses=[pose_from_xz_yaw(*p,yaw) for p in paths[d,a]]
        for j,pid in enumerate(ids):
            b=batches[pid]
            if b.ego_id!=pid or b.frame!=ctx.frame or abs(b.dt-.2)>1e-7 or not b.modes:
                raise ValueError('Mismatched forecast')
            if b.recording_id!=ctx.recording_id or b.dataset!=ctx.dataset:
                raise ValueError('Forecast from another scene')
            b.check()
            other=ctx.tracks[pid][ctx.frame]
            score=0.
            for m in b.modes:
                profile=m.meta.get('cov_profile',{})
                if profile.get('source')!='conformal':
                    raise ValueError('Apply position calibration to each forecast first')
                cov=profile['cov']
                if len(m.xy)!=15 or len(cov)!=15:
                    raise ValueError('Expected 15 forecast steps')
                score+=m.prob*mode_contact_probability(poses,ego.dimensions,m.xy,other.dimensions,.2,
                                                       cov_profile=cov,other_yaw0=other.yaw)['p']
            score+=b.p_unknown*unknown_contact_probability(poses,ego.dimensions,other.position,
                      other.velocity,other.dimensions,.2,agent_yaw=other.yaw)['p']
            pair[d,a,j]=np.clip(score,0,1)
    return dict(choose(pair,budget,transfer),ids=ids,pair=pair,paths=paths)

def solve_online(ctx,batches,budget=.05,transfer=.02,*,guard="net"):
    """First-contact replay for calibrated 8-mode forecasts at the measured origin.

    Output fields are model scores on the supplied participants. A missed
    budget reports a limitation of this maneuver set, never inevitability.
    """
    from .path_contact import inputs, quadrature, expand
    if hasattr(ctx,'future_ground_truth') or not batches or ctx.ego_id in batches:
        raise ValueError('Expected OnlineContext and nonempty neighbor forecasts')
    e=ctx.tracks[ctx.ego_id][ctx.frame]
    ids=sorted(batches)
    others=[]; forecasts=[]
    for i in ids:
        b=batches[i]
        if (b.ego_id!=i or b.frame!=ctx.frame or b.recording_id!=ctx.recording_id
                or b.dataset!=ctx.dataset or abs(b.dt-.2)>1e-7 or len(b.modes)!=8):
            raise ValueError("Forecast does not match current context and QTP specification")
        b.check()
        profiles=[m.meta.get("cov_profile",{}) for m in b.modes]
        if any(k.get("source")!="conformal" for k in profiles):
            raise ValueError("Apply position calibration to each forecast first")
        others.append(ctx.tracks[i][ctx.frame])
        forecasts.append(([m.xy for m in b.modes],[p["cov"] for p in profiles],
                          [m.prob for m in b.modes]+[b.p_unknown]))
    s,_=inputs([e]*len(ids),others,forecasts,static=True)
    if guard not in ("net","added"):raise ValueError("Expected guard net or added")
    q,h=(v[:,:,0].astype(float).clip(0,1) for v in quadrature(s,np.zeros((1,2)),transitions=True))
    added=expand(h).transpose(1,2,0)
    pair=expand(q).transpose(1,2,0)
    result=choose(pair,budget,transfer,added=added if guard=="added" else None)
    W=result['risk'].max(0)
    Ag=W[result['transfer']<=transfer].min()
    speed=np.linalg.norm(e.velocity)
    yaw=np.arctan2(*e.velocity) if speed>1e-6 else e.yaw
    fw=np.array([np.sin(yaw),np.cos(yaw)])
    paths=e.position+longitudinal([speed],np.arange(1,16)*.2)[0,...,None]*fw
    return dict(result,ids=ids,pair=pair,added=added,removed=np.maximum(0,added+pair[:,:1]-pair),guard=guard,paths=paths,O=1-np.prod(1-q[:,7]),R0=W[0],
                Ac=W[:2].min(),Ae=W.min(),Ag=Ag,delta=W[0]-Ag,
                budget_met=bool(result['feasible'].any()))
