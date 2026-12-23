"""Trace where decomposed risk changes a ranking, actuator or outcome."""
from pathlib import Path
import csv,json,gzip,copy,argparse
import numpy as np
import audit_commands as replay

def actuator(u,h,ref):
    pos,v,xy,_=h
    x,y,a=xy[0]
    tx,ty,q=replay.axis(ref,pos[0]+max(3.7,v[0]*.41))
    dx,dy=tx-x-np.sin(q)*u[1],ty-y+np.cos(q)*u[1]
    k=2*(dy*np.cos(a)-dx*np.sin(a))/max(.5,dx*dx+dy*dy)
    st=np.clip(np.arctan(2.85*k)/(1.15-.023*min(v[0],14)),-.65,.65)
    return np.array([min(1.,max(0.,-.19*u[0])), max(0.,.18*u[0]),st])
def run(carla,subset,scene):
    rows=[]
    episodes={p.name.split('.')[0]:json.load(gzip.open(p)) for p in (carla/subset/scene).glob('*.json.gz')}
    episode=episodes['full'];seq=episode['log'];spec=episode['spec'];history=[]
    refs=[replay.roads[w] for w,_,_ in spec['poses']]
    controller=(replay.reserve if 'aux' in seq[0] else replay.planner).Selector(refs,'full',spec['targets'],spec['cruise'][0])
    for n,s in enumerate(seq):
        if episode['collisions'] and s['frame']>=episode['collisions'][0][0]:break
        xy=np.asarray(s['xyz'])[:,[0,1,3]];xy[:,2]*=np.pi/180
        pos=np.asarray(s['pos']);v=np.asarray(s['v']);history.append((pos,v,xy,None))
        if n%5:continue
        if n<10:
            prev=v-.5*np.asarray(s['info'].get('observed_a',0.))
            h=[(pos,prev,xy,None)]*(10-n)+history
        else:h=history
        tentative={}
        for policy in ('noP','direct','full'):
            c=controller if policy=='full' else copy.copy(controller)
            c.mode=policy;r=c.decide(h)
            if r:tentative[policy]=(r,actuator(c.command(h[-1]),h[-1],refs[0]))
        if not tentative:continue
        assert len(tentative)==3
        z=tentative['full'][0]
        gap=np.array(z['shared'])+z['extra']-z['multi']
        assert gap.min()>-1.e-8
        info=dict(subset=subset,scene=scene,time=round(n*.05,2),pre_roll=int(n<10),
             n_candidates=len(gap),different_peaks=int((gap>1.e-7).sum()),
             above_one=int(((gap+z["multi"])>1+1.e-7).sum()),max_score=round(float((gap+z["multi"]).max()),7),
             largest_excess=round(float(gap.max()),7),chosen_excess=round(float(gap[z['k']]),7),
             proposal_full=z['k'])
        for other in ('noP','direct'):
            info['proposal_'+other]=tentative[other][0]['k']
            info['ranking_'+other]=int(tentative[other][0]['k']!=z['k'])
            info['actuator_'+other]=int(max(abs(tentative[other][1]-tentative['full'][1]))>1e-7)
        rows.append(info)
    return rows
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args();replay.configure(args.source)
    carla=args.source/'carla';rows=[]
    for subset in ('demonstrations','tests','after'):
        cycles=[]
        for p in sorted((carla/subset).glob('*/full.json.gz')):cycles+=run(carla,subset,p.parent.name)
        rows.extend(cycles)
        keys=['n_candidates','above_one','different_peaks','ranking_noP','actuator_noP','ranking_direct','actuator_direct']
        print(subset,len(cycles),{key:sum(r[key] for r in cycles) for key in keys},'any_excess',sum(r['different_peaks']>0 for r in cycles))
    replay.save(args.out/'ranking.csv',rows)
if __name__=='__main__':main()
