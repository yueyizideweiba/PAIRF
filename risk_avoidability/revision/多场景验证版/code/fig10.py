"""Regenerate the synchronized CARLA plate from the two unmarked camera files."""
import gzip,json,os,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.font_manager as fm
from matplotlib.patches import Circle
fm.fontManager.addfont('/usr/local/share/fonts/simsun.ttc')
plt.rcParams.update({'font.family':'SimSun','pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False,'font.size':8.5})
folder=Path(os.environ.get('D',Path(__file__).resolve().parents[1]))/'carla/logs'
f=plt.figure(figsize=(6.86,2.37))
ink='#152c3b';cols=['#9e3923','#00695f']
fr=142
for row,mode in enumerate(['noP','mean']):
 src=folder/f'merge_{mode}'
 q=json.load(gzip.open(src.with_suffix('.json.gz')))
 c=q['camera']; assert (c['width'],c['height'])==(1320,650)
 t=q['log'][fr]
 tm=[next(u['step'] for u in q['log'] if u['cmd'][i]>.5)/20 for i in [0,2,3]]
 gap=t['x'][2]-t['x'][3]-4.79178
 assert np.isclose(gap,[-.03208745,2.22979742][row])
 if not row:assert any(a[0]==t['frame'] and set(a[1:3])=={'R','T'} for a in q['collisions'])
 else:assert not q['collisions']
 im=np.frombuffer(subprocess.check_output(['ffmpeg','-loglevel','error','-threads','2','-i',str(src.with_suffix('.mp4')),'-vf',f'select=eq(n\\,{fr})','-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','-']),np.uint8).reshape(650,1320,3)
 pix=np.array([660+(t['x'][j]-17)*660/(np.tan(np.deg2rad(47))*(47-t['xyz'][j][2]-.95)) for j in range(4)])
 y=.515-row*.416
 f.text(.019,y+.191,['去掉 P','计入 P'][row],rotation=90,ha='center',va='center',color=cols[row],size=9)
 a=f.add_axes([.062,y,.271,.38])
 a.set(xlim=[2.35,6.6],ylim=[-.56,2.55]);a.axis('off')
 for i,u in enumerate(tm):
    a.text(2.42,2-i,'ERT'[i],ha='center',va='center',color=ink)
    a.plot([2.67,6.48],[2-i]*2,color='#c5d1d4',lw=.55)
    a.scatter(u,2-i,c=cols[row],s=16,zorder=5)
    a.text(u+.14,2-i,'%.2f'%u,va='center',ha='left',color=cols[row],bbox={'fc':'white','pad':.3,'ec':'none'})
 for j,(width,xc,x0) in enumerate([(415,949,.352),(217,854,.718)]):
    w=[.353,.28][j];ph=width*.38*2.37/(6.86*w)
    ax=f.add_axes([x0,y,w,.38]);ax.axis('off')
    ax.imshow(im,interpolation='none',aspect='equal')
    ax.set(xlim=[xc-width/2,xc+width/2],ylim=[325+ph/2,325-ph/2])
    if not j:
        for i,l in enumerate(['自车 E','F','R','T']):
            x=pix[i]
            ax.annotate(l,xy=(x,305 if i!=1 else 299),xytext=(x,273),ha='center',va='center',color='white',fontsize=8.0,arrowprops=dict(arrowstyle='-',lw=.7,color=ink),bbox=dict(fc=ink,ec='none',pad=1))
        ax.plot([xc-width/2,xc+width/2],[377]*2,lw=.45,c='#31565e',alpha=.3)
        ax.text(xc,381,'尾车 T   后车 R   自车 E   前车 F',ha='center',va='center',size=7.4,c=ink,bbox=dict(fc='white',ec='none',alpha=.92,pad=1))
    else:
        x=(pix[3]+pix[2])/2
        label=['传感器记录追尾','纵向净距 2.23 m'][row]
        ax.text(xc,287,label,ha='center',va='center',size=8.0,c='white',bbox=dict(fc=cols[row],ec='none',pad=1.4))
        if row==0:
            ax.add_patch(Circle((x,325),15,fill=False,lw=1.2,ec=cols[row]))
        else:
            ax.annotate('',xy=(x-14,325),xytext=(x+14,325),arrowprops=dict(arrowstyle='<->',lw=1,color=cols[row],shrinkA=0,shrinkB=0,mutation_scale=6))
        for idx,label in [(3,'T'),(2,'R')]:ax.text(pix[idx],356,label,ha='center',va='center',color=ink,size=8.3)
for pos,label in zip([.196,.531,.86],['（a）制动起点 / s','（b）车队位置　7.10 s','（c）两后车局部']):
 f.text(pos,.963,label,ha='center',va='center',size=9.0,c=ink)
f.text(.52,.044,'自车 E、后车 R 和尾车 T 首次明显制动的时刻均提前 0.60 s',ha='center',va='center',size=8.25,c=ink)
for ext in ['svg','pdf','png']:f.savefig(Path(__file__).resolve().parent/'figures'/('fig10.'+ext),dpi=370)
