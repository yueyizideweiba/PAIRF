"""Check every embedded history against the archived experiment records."""
from pathlib import Path
import json,subprocess
import numpy as np
import pandas as pd
import re
from PIL import Image

def main():
    store=json.loads(Path('viewer-data.js').read_text()[len('const cases='):-2])
    result=pd.read_csv('response.csv')
    n=0
    for row in result[result.warm&(result['mode']!='driver')].itertuples():
        key=f'{row.event}.{row.config}.{row.mode}.{round(row.delay*10)}.{int(row.backup)}'
        s=store[key]
        z=np.cumsum(s['data'],axis=0)*.001
        assert len(z)==row.n
        assert abs(z[:,7].min()-row.min_front)<.000501
        assert abs(z[:,8].min()-row.min_rear)<.000501
        assert int(bool(s['overlap']))==row.overlap
        n+=1
    assert len(store)==n==1152
    print(n,'embedded trajectories match archived measurements')
    for name in ('index.html','README.md'):
        links=re.findall(r'(?:href|src)="([^"]+)"',Path(name).read_text()) if name.endswith('.html') else re.findall(r'\]\(([^)]+)\)',Path(name).read_text())
        for link in links:
            if not link.startswith(('http','#')):
                assert Path(link).is_file(),(name,link)
    print('offline links PASS')
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json','response8676.mp4']))
    assert int(info['streams'][0]['nb_frames'])==221
    gif=Image.open('response8676.gif')
    assert gif.n_frames==111
    gif.seek(gif.n_frames-1)
    print('hybrid response 221 MP4 frames, 111 GIF frames PASS')

if __name__=='__main__':
    main()
