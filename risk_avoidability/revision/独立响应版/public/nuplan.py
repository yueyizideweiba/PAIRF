"""Use the first 256 archive members of nuPlan, independent of outcomes."""
import requests,tarfile,orjson,collections,hashlib,gzip,csv
from pathlib import Path
url='https://huggingface.co/datasets/EMERGE-lab/GPUDrive-NuPlan-MiniSet/resolve/00b5142d7ab76c6a54da6a3d8273d170c7880060/nuplan.tar.gz'
with requests.get(url,timeout=60,stream=True,headers={"Range":"bytes=0-459999999"}) as r, open('nuplan.csv','w') as out:
 print(r.status_code,r.headers.get('Content-Length'),r.headers.get('Content-Range'),flush=True)
 r.raise_for_status()
 w=csv.writer(out);w.writerow(['j','file','scenario','sha256','log','frames','tracks','ego','is_sdc'])
 with tarfile.open(fileobj=r.raw,mode='r|gz',bufsize=65536) as t:
    for i,p in enumerate(t):
      if not p.size:continue
      raw=t.extractfile(p).read()
      a=orjson.loads(raw);k=a['metadata']['sdc_track_index'];j=12000+i
      if i==1:print(a['metadata'].keys(),[l for l,x in enumerate(a['objects']) if x.get('is_sdc')],k,flush=True)
      fh=Path(f'raw/{j}.json.gz')
      if not fh.exists():fh.write_bytes(gzip.compress(raw,1,mtime=0))
      w.writerow([j,p.name,a['scenario_id'],hashlib.sha256(raw).hexdigest(),a['metadata']['log_name'],len(a['objects'][0]['valid']),len(a['objects']),k,int(bool(k<len(a['objects']) and a['objects'][k].get('is_sdc')))])
      out.flush()
      if i%50==0:print(i,flush=True)
      if i>=256:break
