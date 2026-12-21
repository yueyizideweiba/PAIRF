"""Verify the articles and the seven media entries in the current release."""
import json,subprocess,os,re
from verify13 import paper,Path
from formula5 import check
from PIL import Image
root=Path(__file__).resolve().parent
d=Path(os.environ.get('D',root))
preview=Path(os.environ['WORD_PREVIEW']) if os.getenv('WORD_PREVIEW') else None
checks={}
for stem in ('integrated','compact'):
 checks[stem]=paper(stem,preview)
 for loc in ([root,preview] if preview else [root]):
    errors=list(check(loc/(stem+'.pdf')))
    assert not errors,errors[:3]
print(checks,flush=True)
web=(d/'index.html').read_text()
for path in re.findall(r'href="([^"]+)"',web):assert (d/path).is_file(),path
checks['media']={}
for key in re.findall(r'\["((?:carla|real)/[a-z]+)"',web):
 assert (d/(key+'.png')).is_file()
 def probe(ext):
    cmd=['ffprobe','-v','error','-select_streams','v:0','-count_packets','-show_entries','format=duration:stream=width,height,nb_read_packets','-of','json',str(d/(key+ext))]
    a=json.loads(subprocess.check_output(cmd))
    return float(a['format']['duration']),a['streams'][0]
 t,shape=probe('.mp4');w,shape2=probe('.webm')
 with Image.open(d/(key+'.gif')) as im:
    ms=0
    for q in range(im.n_frames):
        im.seek(q);ms+=im.info.get('duration',0)
    print(key,t,w,ms/1000,im.n_frames,shape,shape2,flush=True)
    assert t>=9 and abs(w-t)<.2 and abs(t-ms/1000)<.32 and im.n_frames>48
    assert int(shape['nb_read_packets'])==int(shape2['nb_read_packets'])
    checks['media'][key]=dict(mp4=t,webm=w,gif=ms/1000,gif_frames=im.n_frames,**shape)
assert len(checks['media'])==7
(root/'checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2))
