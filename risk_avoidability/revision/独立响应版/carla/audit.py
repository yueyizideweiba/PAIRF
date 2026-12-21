from check import *
import cv2
from itertools import combinations
from PIL import Image
from bs4 import BeautifulSoup as BS
from pathlib import Path
def assess(group):
    rows=[]
    for f in sorted(Path(group).glob('*/*.json.gz')):
        a=json.load(gzip.open(f));log=a['log'];frame=log[0]['frame']
        cutoff=min([item[0]-frame for item in a['collisions']]+[len(log)-1])
        log=log[:cutoff+1]
        xyz=np.array([z['xyz'] for z in log])
        P=footprint(xyz,a['boxes'])
        v=np.array([t['v'][0] for t in log]);smooth=max((v[:-10]-v[10:])*2)
        peak=0.;affected=[]
        pairs=[]
        for i,j in combinations(range(P.shape[1]),2):
            hit=shapely.intersects(P[:,i],P[:,j])
            if hit.any():
                z=shapely.area(shapely.intersection(P[hit,i],P[hit,j]))
                affected.extend(np.flatnonzero(hit))
                peak=max(peak,z.max())
                pairs.append('ERTABCDF'[i]+'ERTABCDF'[j])
        # Whole-body trajectory never extrapolates beyond the defined lane.
        plan=dict(np.load(a['spec']['town']+'.npz'))
        b=np.array([z['pos'] for z in log])
        remain=np.array([plan[k+'_range'][1]-b[:,j].max() for j,(k,s,v) in enumerate(a['spec']['poses'])])
        assert np.min(remain)>0.
        rows.append(dict(batch=group,scene=f.parent.name,mode=a['mode'],min_route_margin=round(remain.min(),4),peak_500ms=round(smooth,4),hard_500ms=int(smooth>=4),box_overlap_frames=len(set(affected)),box_pairs=','.join(pairs),peak_overlap=round(peak,5)))
    return rows
if __name__=='__main__':
    rows=[]
    for name in ('camera','raw','agents','tail','extension','joint'):
        sub=assess(name)
        print(name,len(sub),sum(x['hard_500ms'] for x in sub),sum(x['box_overlap_frames']>0 for x in sub))
        rows.extend(sub)
    save('geometry.csv',rows)
    page=BS(Path('index.html').read_text(),'html.parser')
    for name in ('href','src','poster'):
        for elem in page.find_all(attrs={name:True}):
            value=elem.attrs[name]
            if not value.startswith('#'):assert Path(value).exists(),value
    for f in sorted(Path('.').glob('**/*.mp4')):
        c=cv2.VideoCapture(str(f));assert int(c.get(7))==361 and c.get(5)==20.,f
        print(f,c.get(7),c.get(5))
    for f in sorted(Path('.').glob('*.gif')):
        img=Image.open(f);assert img.n_frames>=180 and img.info['loop']==0
        print(f,img.n_frames,img.size)
