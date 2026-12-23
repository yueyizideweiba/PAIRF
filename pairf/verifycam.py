import cv2,numpy as np,json,os,gzip,zipfile,sys,csv
from pathlib import Path
c=Path(os.environ['ROOT'])/'closed'
z=zipfile.Path(zipfile.ZipFile(c/'guard/logs.zip'))
def read(path):return json.loads(gzip.decompress(path.read_bytes()))
def hits(d):
 pairs={}
 for frame,a,b,_ in d['collisions']:pairs.setdefault(''.join(sorted([a,b])),frame-d['log'][0]['frame'])
 return pairs
rows=[]
for a in [*sorted(Path('camera').glob('*/*.json.gz')),*sorted(Path('altcam').glob('*/*.json.gz')),*sorted(Path('closecam').glob('*/*/*.json.gz'))]:
 name=a.parent.name;m=a.name.split('.')[0]
 if name=='close_middle31':p=Path('revisedclose' if a.parts[1]=='trial' else 'close')/name/a.name
 elif name=='weak47':p=Path('grid')/name/a.name
 elif a.parts[0]=='altcam':p=Path('proposed')/name/a.name
 elif name.startswith('third'):p=Path('trials')/name.split('_')[1]/a.name
 elif m=='only_primary':p=Path('priority')/name/a.name
 else:p=z/name.split('_')[0]/name.split('_')[1]/a.name
 d,q=read(a),read(p);ev=hits(q);l,r=d['log'],q['log'];lim=min(ev.values(),default=136)
 assert d['spec']==q['spec'] and d['mode']==q['mode'] and len(l)==len(r)==136 and d['boxes']==q['boxes']
 assert json.load(open(str(a.parent/m)+'.frames.json'))==list(range(136))
 assert hits(d)==ev,(a,hits(d),ev)
 assert [k['frame']-l[0]['frame'] for k in l]==list(range(136))
 assert all(x['cmd']==y['cmd'] and x['steer']==y['steer'] and x['xyz']==y['xyz'] for x,y in zip(l[:lim],r[:lim])),a
 delta=np.linalg.norm(np.array([k['xyz'] for k in l])[:,:,:2]-np.array([k['xyz'] for k in r])[:,:,:2],axis=2)
 assert delta[:lim+1].max()<.04
 cap=cv2.VideoCapture(str(a.parent/(m+'.mp4')), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS,1])
 assert cap.get(cv2.CAP_PROP_FPS)==20 and cap.get(cv2.CAP_PROP_FRAME_WIDTH)==cap.get(cv2.CAP_PROP_FRAME_HEIGHT)==920
 assert sum(cap.grab() for _ in range(137))==136;cap.release()
 rows.append([str(a.parent.parent),name,m,136,ev,delta[:lim].max(),delta[:lim+1].max(),delta.max()])
 print(*rows[-1])
with open('audit/camera.csv','w') as fp:
 w=csv.writer(fp);w.writerow(['root','name','method','frames','pair_first_frame','max_diff_pre_m','max_diff_including_first_m','max_diff_all_m']);w.writerows(rows)
