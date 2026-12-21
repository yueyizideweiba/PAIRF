"""Independently compare every animation track row against the recorded CSV; check decoded streams."""
from pathlib import Path
import pandas as pd, numpy as np
import ast,json,subprocess,hashlib
from scipy.ndimage import map_coordinates
from xml.etree import ElementTree as ET
V=Path(__file__).resolve().parent
P=V/'study/dynamic'
CLIPS=ast.literal_eval((V/'rolling13.py').read_text().split('CLIPS=')[1].split('\ndef trajectory')[0])
def validation():
    report={}
    for name,(ds,r,e,a,b,lo,hi,span) in CLIPS.items():
        src=Path('highD_inD_exiD_rounD')/(ds+'-dataset')/'data'
        pre=src/str(r)
        raw=pd.read_csv(str(pre)+'_tracks.csv',usecols=range(11))
        meta=pd.read_csv(str(pre)+'_recordingMeta.csv').iloc[0]
        info=pd.read_csv(str(pre)+'_tracksMeta.csv').set_index('trackId')['class'].str.lower()
        raw=raw.loc[raw.frame.between(lo,hi)].sort_values(['trackId','frame'])
        z=pd.read_csv(P/f'{ds}_{r}_tracks.csv.gz').sort_values(['trackId','frame'])
        for k in ('frame','trackId','xCenter','yCenter','width','length','xVelocity','yVelocity'):
            np.testing.assert_allclose(raw[k],z[k],atol=1.e-9,rtol=0)
        np.testing.assert_allclose(raw.heading.to_numpy()*np.pi/180+z.yaw.to_numpy(),np.pi/2,atol=1.e-10)
        assert (info.loc[z.trackId].to_numpy()==z['class'].to_numpy()).all()
        d=dict(np.load(P/(name+'.npz')))
        h,t,f,m=d['h'],d['t'],d['score'],d['maps']
        assert len(t[0])==hi-lo+1 and meta.frameRate==25 and np.isclose(d['scale'],meta.orthoPxToMeter*dict(inD=12,rounD=10,exiD=6)[ds])
        for k,i in enumerate([e,a,b]):
            np.testing.assert_allclose(t[k],z[z.trackId==i].to_numpy()[:,2:9].astype(float))
        csv=pd.read_csv(V/'web'/(name+'.csv'))
        np.testing.assert_allclose(csv,np.c_[np.arange(lo,hi+1),np.linalg.norm(t[:,:,5:],axis=-1).T,f,h],atol=1.e-7)
        delta=np.abs(np.diff(m,axis=0)).mean((1,2))
        assert (delta>0).all() and np.isfinite(h).all() and np.min(h)>=0 and np.max(h)<=1.00001
        XY=(t[0,:,:2]-d['center'])*(192/span)+[96,72]
        grid=map_coordinates(m,[np.arange(len(h)),XY[:,1],XY[:,0]],order=1)
        dev=np.max(abs(grid-f.max(1)))
        assert dev<.005,(name,dev)
        if name=='round':
            assert (f[:,0]>f[:,1]).all() and list(np.flatnonzero(h[:,1]>h[:,0])+lo)==list(range(21268,21279))
            assert [h[:,0].argmax()+lo,f[:,0].argmax()+lo,h[:,1].argmax()+lo]==[21186,21232,21272]
        files={}
        for ext in ['mp4','gif']:
            path=V/'web'/f'{name}.{ext}'
            v=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,duration,width,height','-of','json',str(path)]))['streams'][0]
            assert int(v['nb_read_frames'])==len(h)//(2 if ext=='gif' else 1)
            assert abs(float(v['duration'])-len(h)/25)<.05
            assert v['width']==(1600 if ext=='mp4' else 896)
            files[ext]=v
        report[name]=dict(rows=len(z),frames=len(h),max_interpolation_delta=float(dev),min_field_change=float(delta.min()),streams=files)
    assert sum(v['frames'] for v in report.values())==522
    cells=ET.parse(V/'figures/framework13.drawio').findall('.//mxCell')
    assert len(set(c.attrib['id'] for c in cells))==len(cells)>200
    return report
if __name__=='__main__':print(validation())

