"""Read-only replay audit. Run with python -B insight/verify.py from a full archive.

Recompute four-axis projections, time-weighted exposure and candidate ranking
from the captured predictions. The C++ renderer is checked against NumPy at
the physical origin and at displaced locations, independently of the movie.
"""
from pathlib import Path
import csv
import gzip
import json
import subprocess
import numpy as np
from PIL import Image

from samples import HERE, CARLA, frames, source
from viewer import field, focus


def read_gz(path):
    with gzip.open(path) as f:
        return json.load(f)


def logs_match(name):
    archived = source(name)
    observed = read_gz(HERE/'observed'/name/'full.json.gz')
    assert archived['spec'] == observed['spec']
    assert len(observed['log']) == len(archived['log']) == 136
    for logs in (archived['log'], observed['log']):
        assert [r['frame']-logs[0]['frame'] for r in logs] == list(range(136))
    for a,b in zip(archived['log'], observed['log']):
        # Replications may start at different server frame counters.
        assert a.keys() == b.keys()
        assert all(a[k] == b[k] for k in a if k != 'frame'), (name, a['step'])
    return archived['log']


def axes(x):
    # Two unit directions expressed in world coordinates.
    u = x[...,2]
    return np.stack((np.stack((np.cos(u), np.sin(u)), -1),
                     np.stack((-np.sin(u), np.cos(u)), -1)), -2)


def geometry(d):
    e,o = np.broadcast_arrays(d['ego'], d['other'])
    assert e.shape == (5,3,42,len(d['actions']),3)
    ue,uo = axes(e), axes(o)
    normals = np.concatenate((ue,uo), axis=-2)
    extent = np.array([4.79178/2,1.082])
    radii = sum(np.abs(normals @ x.swapaxes(-1,-2)) @ extent for x in (ue,uo))
    diff = o[...,:2]-e[...,:2]
    def projection(dx,dy):
        return abs(np.einsum('...nd,...d->...n', normals, diff-[dx,dy]))
    def exposure(dx,dy):
        q = np.max(projection(dx,dy)/radii, axis=-1)
        w = np.exp2(-np.arange(1,43)/15.)
        v = np.average(np.exp2(-q*q),axis=2,weights=w)
        return v.mean(axis=1).max(axis=0)
    gap = (projection(0,0)-radii).max(axis=-1).transpose(1,2,3,0)
    return gap, exposure


def check_rank(d,gap,primary):
    risk = .5*(gap<=0)+.5*np.clip(1-gap/1.25,0.,1.)
    np.testing.assert_allclose(d['risk'],risk,atol=1e-10,rtol=0.)
    if primary == 0:
        danger = (risk[1,:,0,:]>.05)
        if danger.any():
            primary = 1+int(np.argwhere(danger)[0,1])
    assert primary == int(d['primary'])
    if not primary:
        assert int(d['k']) == 0 and 'safe' not in d
        return primary,False
    p = risk.max(1)
    score = p[:,:,primary-1].mean(0)
    shared = np.minimum(p,p[:,0:1]).max(-1).mean(0)
    extra = np.maximum(0.,p-p[:,0:1]).max(-1).mean(0)
    direct = p.max(-1).mean(0)
    short = np.maximum(p[:,:,primary-1],risk[:,:10].max((1,3))).mean(0)
    actions = d['actions']
    dest,b = actions.T
    assert np.array_equal(b,np.tile([0.,1.5,2.5,3.5,4.5,5.5,6.5],len(b)//7))
    locked = len(b)==7
    cost = .005*b*b + .070*(dest!=0)
    if not locked:
        cost += 2.*((gap[:,:5].min((0,1,3))<.1)&(dest!=0))
    for key, value in dict(score=score,shared=shared,extra=extra,multi=direct,
                           short=short,cost=cost,per_object=p.mean(0)).items():
        np.testing.assert_allclose(d[key],value,rtol=0.,atol=1e-10,err_msg=key)
    safe = score <= max(.05,score.min()+1e-8)
    if not locked and direct[safe].min()>.99:
        safe[6] = True
    np.testing.assert_array_equal(d['safe'],safe)
    rank = np.where(safe,shared+extra+cost,np.inf)
    k = int(np.argmin(rank))
    if not locked and ((dest[k]!=0 and direct[k]>.99 and direct[6]<=direct[k]+1e-10)
                       or (dest[k]==0 and score[k]>.45)):
        k = 6
    assert k == int(d['k']), (int(d['step']),k,d['k'])
    return primary, bool(k!=np.argmin(rank))


def review(name):
    log = logs_match(name)
    published = json.loads((HERE/(name+'.json')).read_text())
    observed = list(frames(name))
    assert len(observed) == len(published) == 28
    candid = active = fallback = primary = 0
    field_error = interp_error = 0.
    for i,(d,r) in enumerate(zip(observed,published)):
        step = i*5
        assert int(d['step']) == step
        assert r['time'] == step/20
        assert r['video'] == step/10 + 3*(step>focus[name])
        xyz = np.array(log[step]['xyz'])[:,[0,1,3]]
        xyz[:,2] = np.deg2rad(xyz[:,2])
        np.testing.assert_array_equal(xyz,d['xy'])
        np.testing.assert_array_equal(d['v'],log[step]['v'])
        for key in ('k','primary','actions','score','shared','extra','per_object','cost','safe','v'):
            assert (key in r)==(key in d)
            if key in d:
                np.testing.assert_array_equal(r[key],d[key])
        gap,exposure = geometry(d)
        primary,override = check_rank(d,gap,primary)
        if primary:
            initial=d['score']<=max(.05,d['score'].min()+1.e-8)
            direct=d['risk'].max((1,3)).mean(0)
            np.testing.assert_array_equal(initial,r['initial'])
            np.testing.assert_allclose(direct,r['direct'],rtol=0.,atol=1e-10)
            assert r['reopened']==bool((len(initial)>7 and direct[initial].min()>.99 and not initial[6]))
        active += int(bool(primary))
        fallback += int(override)
        candid += len(d['actions'])
        selected = int(d['k'])
        assert log[step]['info'].get('k',0)==selected
        # Physical starting point, and a second location translated in both axes.
        for x,y in ((0.,0.), (2.7,-1.2)):
            exact = exposure(x,y)
            cpp = np.array([field(d,k,1,1,.3,x,y)[0,0] for k in range(len(exact))])
            field_error = max(field_error,float(abs(exact-cpp).max()))
            np.testing.assert_allclose(cpp,exact,atol=1e-11,rtol=0.)
            if x==0.:
                interp_error = max(interp_error,abs(float(exact[selected])-r['exposure']))
        # White dot is drawn at output pixel (225,420). The renderer samples
        # source row 93 + 1/3 by OpenCV's 1/32-pixel bilinear lookup table.
        frac = 11./32
        expected = (1-frac)*exposure(.1,0.)[selected]+frac*exposure(-.2,0.)[selected]
        np.testing.assert_allclose(r['exposure'],expected,rtol=0.,atol=1e-10)
        assert interp_error<.01
    print(f'{name:10} frames={len(log)} decisions={len(published)} candidates={candid} '
          f'active={active} post_rank_overrides={fallback} max_field_error={field_error:.3g} '
          f'max_display_interpolation_error={interp_error:.6g}',flush=True)
    return published


def timing(records):
    q = np.loadtxt(HERE/'timing.log',skiprows=1)
    assert q.shape == (28,4)
    np.testing.assert_array_equal(q[:,0], np.arange(28)*5)
    np.testing.assert_array_equal(q[:,1], [r['k'] for r in records])
    np.testing.assert_allclose(q[:,2], [r['exposure'] for r in records],atol=5.1e-7,rtol=0.)
    print(f'Archived online run: {len(q)} renders, median={np.median(q[:,3]):.2f} ms, '
          f'max={max(q[:,3]):.1f} ms. Display timings only.')


def events(z):
    pairs = {}
    for f,a,b,_ in sorted(z['collisions']):
        if a in set('EXYABC') and b in set('EXYABC'):
            pairs.setdefault(''.join(sorted((a,b))),f-z['log'][0]['frame'])
    return pairs


def chain_audit():
    with (HERE/'chains.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len({(r['scene'],r['mode']) for r in rows})==288
    for r in rows:
        where = CARLA/'tests' if r['mode'] in ('one','brake','noP','direct') else HERE.parent/'comparison/test'
        path = where/r['scene']/(r['mode']+'.json.gz')
        z = read_gz(path)
        pairs = events(z)
        start = min(pairs.values(),default=None)
        assert len([k for k in pairs if pairs[k]==start])<=1
        first = [k for k in pairs if pairs[k]==start]
        later = [k for k in pairs if pairs[k]>start]
        assert '|'.join(first)==r['first'] and '|'.join(later)==r['later']
        assert ' '.join('%s=%.2f'%(k,f/20.) for k,f in pairs.items())==r['times']
        ef = 'E' in r['first']
        pl = any('E' not in k for k in later)
        flags = [ef,bool(first) and not ef,bool(later),pl,ef and pl]
        assert [int(r[k]) for k in ('ego_first','peer_first','new_pair','peer_later','ego_to_peer')]==flags
        paired = HERE/'paired'/r['scene']/path.name
        if paired.exists():
            cam = read_gz(paired)
            assert events(cam)==pairs
            stop = start if pairs else len(z['log'])
            assert len(cam['log'])==len(z['log'])==136
            for k in ('xyz','v','cmd','steer','lat','info','cause','external'):
                assert [a[k] for a in cam['log'][:stop]]==[a[k] for a in z['log'][:stop]]
    print('First and later pairs independently recounted for 288 runs. Paired camera traces agree before first contact.')


def media():
    # Each source uses half speed, with independent freeze intervals.
    replay = {'deep_Town04_2_34_a':51, 'deep_Town07_1_06_n':60}
    radar={'event8469':135, 'event8657':131, 'event8676':151, 'response8676':221}
    for name in [*focus,'peers','left0','crossing6','merge0',*('three_'+key for key in focus),*replay,*radar]:
        path = (HERE.parent/'crash/natural' if name in radar else HERE)/(name+'.mp4')
        fps = 20 if name in radar else 5 if name in replay else 10
        n = radar[name] if name in radar else replay[name] if name in replay else 166 if name in focus else 136 if name=='peers' or name.startswith('three_') else 156
        x = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2',
             '-i',str(path),'-map','0:v:0','-progress','pipe:1','-nostats','-f','null','-'],text=True)
        report = dict(s.split('=',1) for s in x.splitlines() if '=' in s)
        assert report['progress']=='end' and int(report['frame'])==n
        assert abs(float(report['out_time_us'])*1e-6-n/fps)<.01
        duration = 0
        with Image.open(path.with_suffix('.gif')) as g:
            for i in range(g.n_frames):
                g.seek(i)
                g.load()
                duration += g.info['duration']
            assert (g.n_frames==(n+1)//2 if name in radar else g.n_frames==n-12 if name in replay else g.n_frames>70)
            assert abs(duration-n*1000/fps)<150,(name,duration)
            print(f'{name:10} MP4={n} GIF={g.n_frames} frames, GIF duration {duration/1000:.2f}s',flush=True)
        with Image.open(path.with_suffix('.png' if name in replay or name in radar else '.jpg')) as pic:
            expected=(1440,836) if name in radar else (3044,1214) if name in replay else (1600,900) if name in focus else (1540,852) if name.startswith('three_') else (1920,1080) if name=='peers' else (1600,1000)
            assert pic.size==expected,(name,pic.size)
            # Prevent substitution of the old dark banner via stale exports.
            assert np.mean(np.asarray(pic)[:45].min(axis=2)>235)>.86,name



if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O so assertions are active')
    records = {name:review(name) for name in focus}
    timing(records['middle'])
    chain_audit()
    media()
    print('All trace, score, field and media checks passed.')
