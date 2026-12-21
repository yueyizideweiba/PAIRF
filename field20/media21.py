"""Actual controller traces only. Coordinates in metres; common moving camera for paired views."""
from pathlib import Path
from PIL import Image,ImageFont,ImageDraw
import cv2, numpy as np,os,sys,subprocess,functools,shutil,json
R=Path(os.environ['R']);D=Path(os.environ['D']);assets=R/'revision/paper/assets'
media=D/'media';traces=D/'study/traces';traces.mkdir(exist_ok=True,parents=True)
dark='#142f45'; sea='#096d77';rust='#ac402a';paper='#f5f6f1'; gold='#ffd268'
@functools.lru_cache(None)
def font(n):return ImageFont.truetype('/usr/local/share/fonts/simsun.ttc',n)
def txt(d,xy,t,n=20,c=dark,anchor='lm',bg=None):
    d.text(xy,t,anchor=anchor,font=font(n),fill=c,stroke_fill=bg,stroke_width=2 if bg else 0)
@functools.lru_cache(None)
def symbol(col):
    im=Image.open(assets/(col+'.png')).convert('RGBA')
    a=np.array(im)
    outline,_=cv2.findContours((a[:,:,:3].min(2)<220).astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    c=max(outline,key=cv2.contourArea);mask=np.zeros(a.shape[:2],np.uint8);cv2.drawContours(mask,[c],0,255,-1)
    im.putalpha(Image.fromarray(mask));return im.crop(im.getbbox()).transpose(Image.Transpose.FLIP_LEFT_RIGHT)
@functools.lru_cache(1000)
def car(col,angle,n):
    im=symbol(col);im=im.resize((n,round(n*im.height/im.width)),Image.Resampling.LANCZOS)
    return im.rotate(angle,expand=True,resample=Image.Resampling.BICUBIC)
cases=[('main_aware_7511473_893','后车主动避让','限制横移后，后车继续跟随自车，较早减速。','follow'),
('main_resume_7511453_363','横穿车观察后起步','自车转向期间减速，横穿车利用空隙先行。','release'),
('main_cross_7511467_772','路口交叉通行','自车减速并减小横移，后车推迟到达冲突点。','junction')]
def draw(t,arr,name,why,num):
    im=Image.new('RGB',(1280,800),paper);d=ImageDraw.Draw(im)
    txt(d,(22,33),name+'  /  场景 '+str(num),28)
    txt(d,(1258,33),'四车闭环仿真    仅控制自车    0.5 倍速',20,dark,'rm')
    cx=arr['buffer'][0,3,0];f=np.clip((t-12)/94,0,1);f=f*f*(3-2*f)
    lo=arr['buffer'][0,2,0]-7; hi=arr['buffer'][0,1,0]+9
    xy0=(lo+hi)/2; viewx=xy0*(1-f)+(cx-4)*f
    viewy=(arr['buffer'][0,3,1]*.48)*(1-f)-1.5*f
    sc=min(616/(hi-lo),400/(abs(arr['buffer'][0,3,1])+11))*(1-f)+17.5*f
    for l,key in enumerate(['bufferplain','buffer']):
        p=arr[key];q=min(t,len(p)-1);g=arr[key+'gap'][:q+1,-1];gap=g[-1]
        u=16+632*l; color=[rust,sea][l]; label=['去掉新增风险项 P','PAIRF 完整决策'][l]
        d.rectangle((u,65,u+616,111),fill=color)
        txt(d,(u+15,88),label,23,'white')
        txt(d,(u+601,88),('首次接触  ' if gap<=0 else '全程分离  ' if t==125 else '')+f'{q*.04:.2f} s',21,'white','rm')
        z=Image.new('RGB',(616,412),'#a2b79e');r=ImageDraw.Draw(z)
        def xy(x,y):return (round(308+(x-viewx)*sc),round(206-(y-viewy)*sc))
        def box(x,y,h,b,c):r.rectangle([xy(x,y),xy(h,b)],fill=c)
        for a,b,shade in [(4.8,3,'#7e9282'),(4.6,2.8,'#d8d7c9'),(3.82,2.0,'#f0efe8'),(3.65,1.825,'#4e5d66')]:
            box(-100,a,200,-a,shade);box(cx-b,100,cx+b,-100,shade)
        for x in ():
            if abs(x-cx)>6:box(x,1.82,x+2,1.75,'#b5c1c4')
        for y in [-3.32,3.32]:
            for a,b in [(-100,cx-2.8),(cx+2.8,200)]:box(a,y+.045,b,y-.045,'#fff8df')
        for x in [cx-1.54,cx+1.54]:
            for a,b in [(100,4.65),(-4.65,-100)]:box(x+.0,a,x+.10,b,'#fff8df')
        # Trailing paths and full bodies, drawn to physical scale (4.60 by 1.85 m).
        for k,c in enumerate([gold,'#e0e5e7','#7adeee','#cdf980']):
            traj=[xy(*row) for row in p[max(0,q-40):q+1,k,:2]]
            if len(traj)>1:r.line(traj,fill=c,width=3)
        if gap<=0:
            x,y=xy(cx-1.4,p[q,3,1]*.5);r.ellipse((x-61,y-61,x+61,y+61),outline='#ff7659',width=5)
        for k,c in enumerate(['gold','white','blue','green']):
            x,y,_,_,ang=p[q,k]; a,b=xy(x,y);theta=np.pi/2-ang
            h=car(c,round(np.degrees(theta),1),max(12,round(sc*3.95)))
            z.paste(h,(a-h.width//2,b-h.height//2),h)
            e=np.array([np.cos(theta),np.sin(theta)])*2.3;w=np.array([-np.sin(theta),np.cos(theta)])*.925
            polygon=[xy(*(np.array([x,y])+i*e+j*w)) for i,j in [(1,1),(-1,1),(-1,-1),(1,-1),(1,1)]]
            r.line(polygon,fill=['#ffdf83','#ecece8','#83e1ff','#cefb83'][k],width=2)
            if k==0 and a>611:
                txt(r,(603,42),'自车 E  →',18,gold,'rm',dark)
            if not(5<=a<=611 and 5<=b<=407):continue
            text=['自车 E','前车 F','后车 R','横穿车 C'][k]
            tx=np.clip(a+(77 if k==3 else -14 if k==2 else 0),48,568)
            ty=np.clip(b+([-(sc+24),-sc-23,-sc-27,0][k]),20,392)
            tx=int(tx);ty=int(ty)
            txt(r,(tx,ty),text,18,'white','mm',dark)
        r.line([(22,383),(22+round(5*sc),383)],fill='white',width=4);txt(r,(31+5*sc,383),'5 m',17,'white','lm',dark)
        im.paste(z,(u,112))
        txt(d,(u+6,551),'后车与横穿车的投影间隙',19)
        txt(d,(u+610,551),f'{gap:.2f} m',24,color,'rm')
        x0=u+51; y0=660
        step=int(10*np.ceil(arr["buffergap"][0,5]/20));scale=38/step
        for a in (0,step,step*2):
            y=y0-a*scale
            d.line([(x0,y),(x0+550,y)],fill='#bac6c6',width=1)
            txt(d,(x0-10,y),str(a),16,dark,'rm')
        h=[(x0+i*4.4,y0-v*scale) for i,v in enumerate(g)]
        if len(h)>1:d.line(h,fill=color,width=4,joint='curve')
        x,y=h[-1];d.ellipse((x-5,y-5,x+5,y+5),fill=color)
        for i in range(6):txt(d,(x0+i*110,y0+18),str(i)+(' s' if i==5 else ''),16,dark,'mm')
        txt(d,(u+5,715),'自车横移  %.2f m'%p[q,0,1],19)
        txt(d,(u+610,715),'后车速度  %.1f m/s'%p[q,2,2],19,dark,'rm')
    d.rectangle((0,744,1280,800),fill=dark)
    txt(d,(21,772),why if t>=36 else '左右两组从相同初态出发，邻车根据各自的驾驶规则响应。',22,'white')
    txt(d,(1259,772),'外框为车身边界    首次接触后定格',17,'#e1ebe9','rm')
    return im
def render(case,preview=False):
    id,title,why,stem=case
    src=traces/(id+'.npz')
    if not src.exists():shutil.copy('/dev/shm/'+src.name,src)
    arr=dict(np.load(src))
    t0=len(arr['bufferplain'])-1
    assert arr['bufferplain'+'gap'][:-1].min()>0 and arr['bufferplaingap'][-1,-1]<=0 and arr['buffergap'].min()>0
    assert np.array_equal(arr['buffer'][0],arr['bufferplain'][0])
    def frame(t):return draw(t,arr,title,why,id.split('_')[-1])
    if preview:
        for t in (0,64,t0,125):frame(t).save('/dev/shm/'+stem+str(t)+'.png')
        return
    path=str(media/stem)
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x800','-r','25/2','-i','-','-an','-pix_fmt','yuv420p','-threads','2','-crf','16','-movflags','+faststart',path+'.mp4'],stdin=subprocess.PIPE)
    for t in range(126):
        buf=frame(t).tobytes()
        for j in range(1+(12 if t==0 else 22 if t==125 else 0)):proc.stdin.write(buf)
    proc.stdin.close();assert proc.wait()==0
    frame(t0).save(path+'.png')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',path+'.mp4','-filter_complex_threads','2','-vf','fps=10,scale=960:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse=dither=bayer:bayer_scale=4','-loop','0',path+'.gif'],check=True)
if __name__=='__main__':
    for c in cases:render(c,'preview' in sys.argv)
