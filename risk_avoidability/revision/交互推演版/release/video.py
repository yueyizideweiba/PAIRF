"""CARLA side-by-side view. Both halves are at the time printed above them.
Keep the crash frame as a labelled inset, then follow the resumed right branch."""
import sys,os,subprocess,gzip,json
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
root=Path(__file__).resolve().parent
os.chdir(root);sys.path.insert(0,str(root.parent/'carla'))
from show27 import Clip,text,boxdraw,colors
cv2.setNumThreads(1)
def new(mode):
 c=Clip('left_lin',mode,root);c.scene='left'
 return c
a,b=new('noP'),new('full');assert a.events['AT']==146 and not b.events
W,H=1680,922
color=['#923619','#006356'];ink='#163049';white='white'
def sec(k):return '%.2f s'%(k/20.)
def paint(t):
 global crash
 im=Image.new('RGB',(W,H),'#f9fbfc');d=ImageDraw.Draw(im)
 d.rectangle([0,0,W,68],fill=ink)
 text(d,(20,34),'左转让行与恢复通行   |   九车交互',35,white,'lm',True)
 text(d,(W-24,34),'CARLA 0.9.15    Town10HD_Opt',29,white,'rm')
 for i,c in enumerate((a,b)):
    x=850*i;k=min(t,146) if i==0 else t
    if i==0 and t>146:panel=crash
    else:
        panel=c.draw(k,(0,0,1560,1232),830,656,23)
        if i==0 and t==146:crash=panel
    im.paste(panel,(x,133))
    d.rectangle((x,76,x+830,132),fill=color[i])
    title=('去掉新增项 P' if i==0 else '计入新增项 P')
    if i==0 and t>146: title+='   ·   接触帧定格'
    text(d,(x+18,103),title,29,white,'lm',True)
    text(d,(x+810,103),sec(k),29,white,'rm',True)
    if not i:
        msg='自车 E 沿左转车道接近路口' if k<48 else '自车 E 在 2.40 s 开始制动，尾车继续跟进' if k<146 else '7.30 s　尾车 T 与直行车 A 接触'
    else:
        msg='自车 E 在 0.30 s 开始制动' if k<100 else '自车让行，后车与尾车相继减速' if k<144 else '自车重新起步，尾车尚未进入交汇区' if k<255 else '后车与尾车加速跟进，全程无接触'
    text(d,(x+415,821),msg,26,color[i],'mm',True)
 d.line((0,853,W,853),fill='#cdd3dc',width=2)
 for x,letter,name,n in [(34,'E','自车',0),(196,'R','后车',1),(355,'T','尾车',2),(510,'A','内侧直行',3),(735,'B','外侧直行',4)]:
    boxdraw(d,(x,886),letter,24,colors[n]);text(d,(x+25,886),name,25,ink,'lm')
 text(d,(W-20,886),'计入 P 时自车速度   %.1f m/s'%b.speed[t,0],26,ink,'rm')
 return im
if __name__=='__main__':
 out=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-s',f'{W}x{H}','-r','20','-pix_fmt','rgb24','-i','-','-an','-vcodec','libx264','-pix_fmt','yuv420p','-threads','3','-preset','veryfast','-crf','16','-movflags','+faststart','resume.mp4'],stdin=subprocess.PIPE)
 for t in range(361):
    im=paint(t)
    if t==146: im.save('resume.png')
    out.stdin.write(im.tobytes())
 out.stdin.close()
 assert out.wait()==0
 subprocess.run(['ffmpeg','-v','error','-y','-threads','2','-i','resume.mp4','-filter_complex_threads','3','-filter_complex','fps=10,scale=1080:-2:flags=lanczos,split[m][s];[m]palettegen=stats_mode=diff[p];[s][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle','-loop','0','resume.gif'],check=True)
