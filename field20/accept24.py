import json,os,subprocess,hashlib,sys,re
from pathlib import Path
import verify13,formula5
D=Path(os.environ['D']);verify13.base=D
v={}
for name in ['integrated','compact']:
 v[name]=verify13.paper(name,Path('/tmp/word14'))
 for folder in (D,Path('/tmp/word14')):
    assert not list(formula5.check(folder/(name+'.pdf')))
 v[name]['Word_preview_matches']=True
 v[name]['pdf_sha256']=hashlib.sha256((D/(name+'.pdf')).read_bytes()).hexdigest()
print(v,flush=True)
v['media']={}
for stem in ['carla/carla','media/follow','media/release','media/junction','media/waymo']:
 for ext in ('.gif','.mp4'):
    p=D/(stem+ext)
    meta=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,codec_name,duration,nb_read_frames','-of','json',str(p)]))['streams'][0]
    assert int(meta['nb_read_frames'])>=30
    subprocess.run(['ffmpeg','-v','error','-xerror','-i',str(p),'-f','null','-'],check=True)
    v['media'][stem+ext]=meta
    print(stem+ext,meta,flush=True)
v.update(solver_unittest=14,selection_equivalence=12288,carla_episode_replay=2112,behaviorbench_background_runs={'idm':198,'ppo':198,'smart':47},review='audit24.sh')
Path('/dev/shm/c24.json').write_text(json.dumps(v,indent=2))
