from pathlib import Path
from html.parser import HTMLParser
import sys,re,zipfile,cv2
from PIL import Image
D=Path(sys.argv[1])
class Links(HTMLParser):
    def handle_starttag(self,tag,attrs):
        for k,u in attrs:
            if k not in ['src','poster','href'] or not u or u.startswith('#'):continue
            assert (D/u).is_file(),u
Links().feed((D/'index.html').read_text())
for x in ['carla/resume','carla/fork','carla/weave','public/merge6387','carla/left']:
    cap=cv2.VideoCapture(str(D/(x+'.mp4')))
    frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n=0
    while cap.grab():n+=1
    assert n==frames and n>50
    with Image.open(D/(x+'.gif')) as im:
        assert im.n_frames>50
        for f in range(im.n_frames):im.seek(f);im.load()
        print(x,'video',n,'GIF',im.n_frames,'frames')
    assert (D/(x+'.png')).exists()
