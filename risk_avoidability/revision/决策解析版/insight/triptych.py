"""Print-style plates for the original three-policy comparison. Read the frozen cameras in place."""
from pathlib import Path
import os,sys,subprocess
import numpy as np
from PIL import Image,ImageDraw
base=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base/'carla'))
import movies as old
import visualize
from visualize import font,label
ink='#202427'
def marker(draw,car,tagpos,idx,size=25,ego=False):
    x,y=visualize.point(tagpos)
    delta=(tagpos-car)/np.linalg.norm(tagpos-car)
    pts=[tuple(car+delta*15),tuple(tagpos-delta*12)]
    draw.line(pts,fill='white',width=4)
    draw.line(pts,fill=ink,width=2)
    draw.text((x,y),visualize.NAMES[idx],font=font(size),anchor='mm',stroke_width=2,stroke_fill='white',fill=ink)
def film(name):
    visualize.ROOT=base/'carla/camera'
    old.marker=marker
    dest=base/'insight'/('three_'+name)
    views=[old.View(name,m) for m in old.PROFILES]
    process=subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1540x852','-framerate','10','-i','-','-c:v','libx264','-threads','3','-preset','veryfast','-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)+'.mp4'],stdin=subprocess.PIPE)
    for i in range(136):
        im=Image.new('RGB',(1540,852),'white')
        d=ImageDraw.Draw(im)
        label(d,(22,31),old.TITLES[name],29,ink,'lm',1)
        label(d,(484,31),'CARLA Town05',24,ink,'lm')
        label(d,(1520,31),'仿真时刻 %.2f s'%(i/20),25,ink,'rm')
        d.line((19,59,1520,59),ink,2)
        for j,v in enumerate(views):
            x=17+507*j
            label(d,(x+246,91),old.HEADS[j],26,ink)
            im.paste(v.frame(i,views[2].coords),(x,116))
            action,metric,c=v.description(i)
            label(d,(x+246,744),action,25,ink)
            label(d,(x+246,777),metric,23,'#55595d')
        d.line((19,801,1520,801),ink,1)
        label(d,(20,827),'E 自车     X 交互车     Y 邻道车'+('     A 右前车' if name=='middle' else ''),23,ink,'lm')
        label(d,(1520,827),'实线为已驶路径，接触列在首碰时定格。',22,'#53595e','rm')
        if i==(83 if name=='left' else 90):im.save(str(dest)+'.jpg',quality=95,subsampling=0)
        process.stdin.write(im.tobytes())
    process.stdin.close()
    assert process.wait()==0
    for v in views:v.player.release()
    subprocess.run(['ffmpeg','-loglevel','error','-y','-threads','1','-i',str(dest)+'.mp4','-filter_complex_threads','1','-filter_complex','scale=1100:-2:flags=lanczos,split[t][p];[p]palettegen=stats_mode=full:reserve_transparent=1[pal];[t][pal]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0',str(dest)+'.gif'],check=True)
    print(name,'136 frames')
if __name__=='__main__':
    for name in sys.argv[1:] or old.TITLES:film(name)
