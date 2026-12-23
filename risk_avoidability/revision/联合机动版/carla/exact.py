"""Quantify subpixel OpenDRIVE seam residuals separately from real off-road motion."""
from check import *
def verify(root):
    rows=[]
    for src in sorted(Path(root).glob('*/*.json.gz')):
        z=json.load(gzip.open(src))
        poly=footprint(np.array([t['xyz'] for t in z['log']]),z['boxes'])
        r=roads(z['spec']['town'])
        off=~shapely.covers(r,poly)
        hits=z['collisions']
        pre=hits[0][0]-z['log'][0]['frame'] if hits else len(poly)
        for t,i in zip(*np.where(off)):
            area=poly[t,i].difference(r).area
            rows.append(dict(scene=src.parent.name,mode=z['mode'],step=t,actor='EXYABC'[i],before_or_at_hit=int(t<=pre),area=area))
    save(root+'_outside.csv',rows)
if __name__=='__main__':verify(sys.argv[1])
