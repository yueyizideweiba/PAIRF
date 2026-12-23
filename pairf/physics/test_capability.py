"""Independent sample checks for the acceleration enclosure and the decision rule."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
from capability import BRAKE, LATERAL, DELAY, JERK, envelopes, choose, plan


def samples(v, t, b, lateral, delay):
    """Evaluate speed, arc and acceleration by piecewise closed forms."""
    u = np.maximum(0., t-delay)
    stop = (np.sqrt(2*v/JERK) if v <= b**2/(2*JERK)
            else (v/b+b/(2*JERK) if b else np.inf))
    tbr = np.minimum(u, stop)
    ramp_end = b / JERK
    ramp = tbr <= ramp_end
    vel_end = v - b**2 / (2.*JERK)
    v1 = np.where(ramp, v-.5*JERK*tbr**2, vel_end-b*(tbr-ramp_end))
    v1 = np.maximum(v1, 0.)
    s = np.where(ramp, v*tbr - JERK*tbr**3/6.,
                 v*ramp_end-JERK*ramp_end**3/6.+vel_end*(tbr-ramp_end)
                 -.5*b*(tbr-ramp_end)**2)
    span = max(.001, 2*v)
    amplitude = np.sign(lateral) * min(.32, span/np.pi * min(.12, abs(lateral)/max(v*v,.0001)))
    theta = amplitude * np.sin(np.pi * np.minimum(1.,s/span))**2
    left_limit = np.where(u <= stop, np.minimum(JERK*u,b), 0.)
    kappa = np.where(s >= span, 0., amplitude * np.pi/span * np.sin(2*np.pi*s/span))
    return s + v*np.minimum(t, delay), theta, left_limit, np.abs(v1*v1*kappa)


def tests(root=None):
    speeds = np.r_[0.,1.e-7,.0004,.002,.010,.1,.4,.9,2.,4.,10.,20.,40.,
                   np.random.default_rng(9535).uniform(0.,55., size=12)]
    env = envelopes(speeds)
    fine = envelopes(speeds,intervals=300)
    ok, rho = env.screen()
    assert ok.all() and np.max(rho)<1.
    assert (env.combined[0] == 0.).all()
    assert (env.combined + 1.e-10 >= fine.combined).all()
    assert (env.combined <= np.hypot(BRAKE,LATERAL) + 1.e-12).all()
    assert (env.combined[:,:,0] == 0.).all()
    dense = np.linspace(0.,3.,3001)
    sampled = np.zeros_like(env.combined)
    if root is not None:
        sys.path[:0] = [str(root/'revision/triad'), str(root), str(root.parent)]
        from maneuver import poses, ts, B, L
        np.testing.assert_equal(BRAKE, B)
        np.testing.assert_equal(LATERAL, L)
        stubs=[SimpleNamespace(velocity=np.array([v,0.]),position=np.zeros(2),yaw=0.)
               for v in speeds]
        _, _, angle, dist = poses(stubs)
    for i,v in enumerate(speeds):
        for j,delay in enumerate(DELAY):
            for k,(b,l) in enumerate(zip(BRAKE,LATERAL)):
                if root is not None:
                    s,theta,_,_ = samples(v,ts,b,l,delay)
                    np.testing.assert_allclose(s,dist[i,j,k],atol=1.e-12)
                    np.testing.assert_allclose(theta,angle[i,j,k],atol=1.e-12)
                _,_,ax,ay = samples(v,dense,b,l,delay)
                sampled[i,j,k] = np.max(np.hypot(ax,ay))
                assert ax.max() <= env.longitudinal[i,j,k]+1.e-10
                assert ay.max() <= env.lateral[i,j,k]+1.e-10
    assert (env.combined+1.e-10 >= sampled).all()
    print('Dense 1 ms acceleration samples bounded on', sampled.size,
          'speed/delay/maneuver combinations. Largest enclosure excess',
          round((env.combined-sampled).max(),6),'m/s².')
    if root is not None:
        print('75-step traveled arc and heading match revision/triad/maneuver.py.')
    reject, usage = env.screen(mu=np.full(len(speeds),.4), brake_cap=2., lateral_cap=1.8)
    assert np.all(reject[:,0]) and np.all(usage[:,0]==0.)
    assert not reject[-1,2] and not reject[-1,12]
    assert np.array_equal(reject,env.screen(.4,2.,1.8)[0])
    for limit in [0., -1., np.inf, np.nan]:
        try: env.screen(mu=limit)
        except ValueError: pass
        else: raise AssertionError('invalid friction accepted')
    d = envelopes([20.]*4)
    road = np.ones((4,20),bool)
    F = np.full((4,20),.9)
    F[0,0]=.05
    F[1,1]=.04
    F[2,3]=.02
    F[3,2]=.2
    H = np.zeros_like(F)
    primary = plan([20.]*4,road,F,F,H,H)
    np.testing.assert_equal(primary.grade,[0,1,2,3])
    np.testing.assert_equal(primary.selected,[0,1,3,2])
    degraded = choose(F,H,road,d,mu=.45)
    np.testing.assert_equal(degraded.grade,[0,1,3,3])
    assert not degraded.feasible[2,3]
    assert degraded.selected[2]!=3
    blocked = road.copy()
    blocked[1,1]=False
    assert choose(F,H,blocked,d).grade[1]==3
    road[0,0]=False
    try: choose(F,H,road,d)
    except ValueError: pass
    else: raise AssertionError('infeasible reference accepted')
    print('Low-speed stop, per-start friction, capability, selection, grade and invalid-input checks passed.')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,help='Optional path to risk_avoidability for pose checks')
    tests(p.parse_args().root)
