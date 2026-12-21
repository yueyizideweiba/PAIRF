"""Measured heading, pose and timestamps. Screen coordinates never used for inference."""
from art import *
import art as ar,subprocess as sp,sys,ast
V=Path(__file__).resolve().parent
P=V/'study/dynamic';D=V/'web';D.mkdir(exist_ok=True)
CLIPS=ast.literal_eval((V/'rolling13.py').read_text().split('CLIPS=')[1].split('\ndef trajectory')[0])
titles={'round':'环岛入口的前后车相互作用','merge':'高速匝道的侧向接近','junction':'交叉口的减速与让行'}
hot=LinearSegmentedColormap.from_list('E',[(0,'#2841ae'),(.055,'#2674fa'),(.13,'#17cce7'),(.24,'#59ebbe'),(.42,'#fee979'),(.69,'#ff972a'),(1,'#c72918')])
rgb=['#ffce44','#45e7ff','#bcf668']
lines=['#b06700','#0063a2','#298153']
stroke=[pe.withStroke(linewidth=3.2,foreground='#102331')]
class Clip:
 def __init__(self,k):
    self.key=k
    ds,r,e,b,c,self.lo,self.hi,self.span=CLIPS[k]
    self.ids=[e,b,c];self.tag=f'{ds}  /  {r}'
    self.__dict__.update(dict(np.load(P/(k+'.npz'))))
    self.tracks={int(f):[(int(i),a[0:5].astype(float),a[-1]) for i,a in zip(g.trackId,g.values[:,2:])] for f,g in pd.read_csv(P/f'{ds}_{r}_tracks.csv.gz').groupby('frame')}
    self.bg=plt.imread(Path(ar.home).parents[1]/'highD_inD_exiD_rounD'/f'{ds}-dataset/data/{r}_background.png')[:,:,:3]
    self.time=np.arange(self.hi-self.lo+1)/25
 def map(self,a,j,fs=13,mode='video',heat=True):
    u,v=self.center[j];d=self.span*.5;hh=d*.75;L=u-d;B=v-hh;R=u+d;T=v+hh
    m=float(self.scale);w=self.bg.shape[1];h=self.bg.shape[0]
    a.set(xlim=(L,R),ylim=(B,T),aspect=1,xticks=[],yticks=[],facecolor='#071725')
    for s in a.spines.values():s.set_visible(False)
    x,y=max(0,int(L/m)-1),max(0,int(-T/m)-1)
    im=self.bg[y:int(-B/m)+2,x:int(R/m)+2]
    a.imshow(im,extent=(x*m,(x+im.shape[1])*m,-(y+im.shape[0])*m,-y*m),origin='upper',interpolation='bilinear',alpha=.86)
    r=d/192
    if heat:
        q=self.maps[j]
        a.imshow(q,origin='lower',extent=(L-r,R+r,B-r,T+r),cmap=hot,vmin=0,vmax=1,interpolation='bilinear',alpha=.79*(1-np.exp(-q/.036)),zorder=1)
    scale=1 if mode=='video' else .5
    for k,seq in enumerate(self.t):
        z=seq[max(0,j-31):j+1,:2]
        a.plot(*z.T,color=rgb[k],lw=scale*2.3,zorder=2,path_effects=[pe.withStroke(linewidth=scale*4,foreground=ink)])
    others=[];located=[]
    for i,(x,y,ang,b,l),cl in self.tracks[self.lo+j]:
        if abs(x-u)>d+.5*l or abs(y-v)>hh+.5*l:continue
        k=self.ids.index(i) if i in self.ids else 3
        if cl in ('pedestrian','motorcycle','bicycle'):
            a.scatter(x,y,s=fs*scale*1.5,ec=ink,c='#ff8d7a',zorder=6)
        else:
            car(a,(x,y),ang,b,l,[ego,plum,target,aux][k],kind='truck' if l>6.5 else ['gold','blue','green','white'][k])
            a.images[-1].set_interpolation('bilinear') if l>=1.3 else None
        if L<x<R and B<y<T:
            others.append((x,y,b,l,ang))
            if k<3:located.append((k,x,y,b,l,ang,i))
    labels=[]
    for k,x,y,b,l,ang,i in sorted(located):
        name=('自车 ' if not k else '')+str(i)
        sy=d*(.055 if mode=='video' else .103)
        sx=sy*(3.55 if not k else 1.96)
        def loss(p):
            a0,c0=p
            val=0
            for h0,g0,w0,l0,ang0 in others:
                for t0 in np.linspace(-.4*l0,.4*l0,5):
                    if abs(a0-h0-t0*np.sin(ang0))<sx+.5*w0 and abs(c0-g0-t0*np.cos(ang0))<sy+.5*w0:val+=70
            for px,py,sw in labels:
                if abs(px-a0)<sx+sw and abs(py-c0)<sy*2:val+=900
            return val+np.hypot(x-a0,y-c0)+.4*abs(x-a0)
        pos=min([(np.clip(x+i1*sy,L+sx,R-sx),np.clip(y+j1*sy,B+sy,T-sy)) for j1 in (2.5,-2.5,4,-4,6,-6,0) for i1 in (0,-2,2,-4,4)],key=loss)
        labels.append((*pos,sx))
        a.annotate(name,(x,y),xytext=pos,fontsize=fs,ha='center',va='center',color='white',bbox=dict(fc='#102331',ec=rgb[k],alpha=.94,lw=.7,pad=1.5),zorder=20,arrowprops=dict(arrowstyle='-',shrinkB=5*scale,lw=.9*scale,color=rgb[k],path_effects=[pe.withStroke(linewidth=2*scale,foreground=ink)]))
    if mode=='video':
        a.plot([L+1.4,L+6.4],[B+1.35]*2,'w',lw=3,zorder=22,path_effects=stroke)
        a.text(L+3.9,B+1.85,'5 m',ha='center',c='white',size=11,zorder=23,path_effects=stroke)
    a.set(xlim=(L,R),ylim=(B,T))
 def frame(self,j):
    f=plt.figure(figsize=(16,9),dpi=100)
    def txt(x,y,t,s=15,c=ink,ha='left'):
        f.text(x/1600,1-y/900,t,size=s,ha=ha,va='center',c=c)
    def ax(x,y,w,h):return f.add_axes([x/1600,1-(y+h)/900,w/1600,h/900])
    txt(31,41,titles[self.key],22)
    txt(541,42,self.tag,16,grey)
    txt(986,42,'第 %d 帧    %5.2f s'%(self.lo+j,self.time[j]),16,teal,'right')
    self.map(ax(30,82,960,720),j,15)
    axc=ax(38,832,405,13)
    cb=mpl.colorbar.ColorbarBase(axc,cmap=hot,norm=Normalize(0,1),orientation='horizontal',ticks=[0,.2,.4,.6,.8,1])
    cb.outline.set_visible(False);axc.tick_params(labelsize=11)
    txt(484,842,'风险场暴露值  E   /   未来 3 s 保持速度与航向',14)
    txt(484,873,'底图叠加两车暴露值的较大者，尾迹为过去 1.24 s',12,grey)
    for k,i in enumerate(self.ids):
        x=1045+k*178
        f.add_artist(Line2D([x/1600,(x+28)/1600],[.954]*2,c=lines[k],lw=3,transform=f.transFigure))
        txt(x+37,41,('自车 ' if k==0 else '邻车 ')+str(i),14,lines[k])
    for row,(z,title) in enumerate(zip([self.v,self.score,self.h],['实测速度  /  (m/s)','实际起点的风险场暴露值  E','三秒内的接触权重  W'])):
        t=self.time;top=98+row*252
        txt(1042,top,title,14)
        a=ax(1093,top+32,460,153)
        ymax=[np.ceil(z.max()/2)*2,np.ceil(z.max()*20)/20,1.][row]
        a.set(xlim=(0,t[-1]),ylim=(0,ymax*1.045),xticks=np.arange(int(t[-1])+1),yticks=np.linspace(0,ymax,3))
        a.grid(axis='y');a.tick_params(labelsize=11,pad=5)
        a.axvline(t[j],color='#4c5a6a',lw=1.05,ls='--')
        for k,s in enumerate(z.T):
            c=lines[k+3-z.shape[1]]
            a.plot(t,s,color=c,alpha=.23,lw=1.6,clip_on=False)
            a.plot(t[:j+1],s[:j+1],c=c,lw=2.2,clip_on=False)
            a.scatter(t[j],s[j],s=56,c=c,edgecolors='w',zorder=8,clip_on=False)
            txt(1554-(z.shape[1]-1-k)*81,top,('%.1f' if not row else '%.3f')%s[j],14,c,'right')
    txt(1555,838,'经过时间 / s',13,grey,'right')
    txt(1042,877,'PAIRF   /   实测轨迹回放     25 帧/秒     逐帧更新预测',12,teal)
    f.canvas.draw();buf=f.canvas.buffer_rgba().tobytes();plt.close(f);return buf
 def run(self,test=None):
    dest=D/self.key
    if test is not None:
        sp.run('ffmpeg -loglevel error -y -f rawvideo -pixel_format rgba -video_size 1600x900 -i - -vf scale=960:-2'.split()+[str(dest)+'.png'],input=self.frame(test),check=True);return
    proc=sp.Popen('ffmpeg -loglevel error -y -f rawvideo -pixel_format rgba -video_size 1600x900 -framerate 25 -i - -an -pix_fmt yuv420p -vcodec libx264 -preset fast -crf 16 -threads 3 -movflags +faststart'.split()+[str(dest)+'.mp4'],stdin=sp.PIPE)
    for j in range(len(self.time)):proc.stdin.write(self.frame(j))
    proc.stdin.close();assert proc.wait()==0
    src=['ffmpeg','-loglevel','error','-y','-i',str(dest)+'.mp4']
    sp.run(src+['-vf','fps=12.5,scale=896:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=224:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4','-loop','0',str(dest)+'.gif'],check=True)
    sp.run(src+['-ss',str(self.time[self.score[:,0].argmax()]),'-frames:v','1',str(dest)+'.jpg'],check=True)
if __name__=='__main__':Clip(sys.argv[1]).run(int(sys.argv[2]) if len(sys.argv)>2 else None)

