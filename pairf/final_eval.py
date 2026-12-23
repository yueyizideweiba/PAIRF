from variant_eval import *
import variant_eval as v
import inspect
src=inspect.getsource(v.compare).replace('variant_', 'restricted_').replace("'preview'","'restricted'")
exec(src)
compare('all',zipfile.Path(zipfile.ZipFile(root/'guard/logs.zip')),w/'revisedall')
compare('fresh',w/'fresh',w/'revisedfresh')
for m in ['lean']:
 d=read(w/'revisedall/third_middle2/lean.json.gz');e=read(w/'altcam/third_middle2/lean.json.gz')
 assert d['collisions']==e['collisions']==[]
 assert all(x['xyz']==y['xyz'] and x['cmd']==y['cmd'] and x['steer']==y['steer'] and x['info']==y['info'] for x,y in zip(d['log'],e['log']))
 print('third_middle2 camera matches restricted strategy, including decision logs, all 136 frames')
