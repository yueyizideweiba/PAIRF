from pathlib import Path
import json,hashlib,requests,concurrent.futures
x=json.load(open('tree')); sha=x['sha']
def fetch(o):
 f=o['path']
 if o['type']!='blob' or not (f.endswith(('.py','.ini','.h','.c')) and (f.startswith(('pufferlib/ocean/drive','pufferlib/ocean/benchmark','pufferlib/planning','pufferlib/config','pufferlib/prediction/smart','data_utils/womd')) or len(f.split('/'))<=3) or f.startswith('weights/') or f.endswith(('map_000.bin','map_942.bin','cluster_frame_5_2048.pkl','map_traj_token5.pkl')) or f in ['LICENSE','README.md']):return
 p=Path('bb')/f
 if p.exists():return
 for branch in [sha,'main-behavior-bench',sha]:
  try:
   z=requests.get(f'https://raw.githubusercontent.com/boschresearch/behavior-bench/{branch}/{f}',timeout=45).content
   if hashlib.sha1(('blob %d\0'%len(z)).encode()+z).hexdigest()==o['sha']:
    p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z);return
  except:pass
 print('failed',f,flush=True)
with concurrent.futures.ThreadPoolExecutor(16) as ex:list(ex.map(fetch,x['tree']))
for f,sha1 in json.load(open("sources.json")).items():
    data=(Path("bb")/f).read_bytes()
    if hashlib.sha1(('blob %d\0'%len(data)).encode()+data).hexdigest()!=sha1:
        raise ValueError(f)
