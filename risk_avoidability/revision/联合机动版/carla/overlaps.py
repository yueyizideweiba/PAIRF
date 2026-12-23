"""Compare contact sensors with projected bounding-box overlap."""
from check import *
def report():
    out=[]
    for stage in ['study','revisit','confirm','diagnostic','after','previous','efficient_study','efficient_confirm','efficient_diagnostic','examples','mixed','guard_mixed','guard_study','guard_confirm','guard_diagnostic','yielding','guard_yielding']:
        for f in sorted(Path(stage).glob('*/*.json.gz')):
            a=json.load(gzip.open(f))
            if a['collisions']:continue
            xy=np.array([t['xyz'] for t in a['log']])
            poly=footprint(xy,a['boxes'])
            for i,j in combinations(range(6),2):
                hit=shapely.intersects(poly[:,i],poly[:,j])
                if not hit.any():continue
                area=shapely.area(shapely.intersection(poly[hit,i],poly[hit,j]))
                out.append(dict(stage=stage,scene=f.parent.name,mode=a['mode'],pair='EXYABC'[i]+'EXYABC'[j],
                    frames=int(hit.sum()),peak_area=float(area.max()),first_s=np.flatnonzero(hit)[0]/20.))
    save('noncontact_overlaps.csv',out)
if __name__=='__main__':report()
