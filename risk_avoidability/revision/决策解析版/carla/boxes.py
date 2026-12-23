"""Independently check where OBB overlap differs from CARLA physical collisions."""
from analysis import *
from itertools import combinations
def audit(directory):
    results=[]
    for f in sorted(Path(directory).glob('*/*.json.gz')):
        z=read(f)
        ps=footprint(np.array([s['xyz'] for s in z['log']]),z['boxes'])
        for i,j in combinations(range(6),2):
            hit=shapely.intersects(ps[:,i],ps[:,j])
            if not hit.any(): continue
            pair=''.join(sorted((LABELS[i],LABELS[j])))
            events=[a[0]-z['log'][0]['frame'] for a in z['collisions'] if ''.join(sorted(a[1:3]))==pair]
            areas=shapely.area(shapely.intersection(ps[:,i],ps[:,j]))
            results.append(dict(group=directory,mode=z['mode'],scene=f.parent.name,pair=pair,frames=int(sum(hit)),first=float(np.argmax(hit)*.05),max_area=float(areas.max()),physical=int(bool(events)),sensor_time=None if not events else min(events)*.05))
    return results
if __name__=='__main__':
    a=pd.DataFrame(sum([audit(k) for k in ['before','after','ordinary','cautious','tests','demonstrations']],[]))
    a.to_csv('overlaps.csv',index=False)
    print(a[a.physical==0].to_string(index=False))
