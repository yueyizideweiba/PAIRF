"""Archival figure: matched RGB and vehicle states in an 18-s run. SimSun labels."""
import gzip,json,os,cv2,sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt,matplotlib.font_manager as fm,matplotlib.patheffects as pe
from matplotlib.patches import Circle
from PIL import Image
root=Path(__file__).resolve().parent
D=Path(os.environ.get('D',root))
p=D/'release/logs'
fm.fontManager.addfont('/usr/local/share/fonts/simsun.ttc')
plt.rcParams.update({'font.family':'SimSun','pdf.fonttype':42,'svg.fonttype':'path','axes.unicode_minus':False,'font.size':8.8})
def reader(mode):
 x='left_lin_'+mode
 q=json.load(gzip.open(p/(x+'.json.gz')))
 assert q['camera']==dict(width=1560,height=1232,x=-42,y=21,z=57,fov=90)
 y=q['log']
 assert len(y)==361 and all(z['frame']==y[0]['frame']+z['step'] for z in y)
 xy=(np.array([z['xyz'] for z in y])[:,:,:2]-[-42,21])*780./55.68+[780,616]
 mov=cv2.VideoCapture(str(p/(x+'.mp4')))
 assert int(mov.get(cv2.CAP_PROP_FRAME_COUNT))==len(y)
 def get(t):
    mov.set(cv2.CAP_PROP_POS_FRAMES,t)
    ok,img=mov.read();assert ok
    return cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
 return y,xy,get,q['collisions']
def plate():
 f=plt.figure(figsize=(6.90,3.26))
 ink='#112941';red='#973214';green='#036259'
 for row,mode in enumerate(['noP','full']):
    z,xy,get,coll=reader(mode)
    assert not coll if row else (coll[0][0]-z[0]['frame']==146 and set(coll[0][1:3])=={'A','T'})
    color=red if row==0 else green
    cY=[.52,.089][row];f.text(.018,cY+.196,['去掉新增项','计入新增项'][row],rotation=90,color=color,va='center',ha='center',fontsize=9.4)
    for j,(t,xc,yc,r) in enumerate([(68,730,592,1070),(120,781,681,790),(146,788,743,920)]):
        a=f.add_axes([.04+j*.321,cY,.316,.418]);a.axis('off')
        h=.418*3.26/(.316*6.9)*r
        a.set(xlim=[xc-r/2,xc+r/2],ylim=[yc+h/2,yc-h/2])
        a.imshow(get(t),interpolation='none',aspect='equal')
        for i,col in enumerate(['#ffcf36','#61b3fa','#f76355','#8beb9b','white']):
            x,y=xy[t,i]
            pts=xy[t-39:t+1,i];pts=pts[np.linalg.norm(pts-[x,y],axis=1)>38]
            for kk in range(9):
                pts=pts[np.linalg.norm(pts-xy[t,kk],axis=1)>39]
            if len(pts)>1 and np.max(np.linalg.norm(np.diff(pts,axis=0),axis=1))<15:a.plot(*pts.T,color=col,linewidth=.95,path_effects=[pe.Stroke(linewidth=1.9,foreground=ink),pe.Normal()])
        if j==2 and not row:
            a.add_artist(Circle(xy[t,2:4].mean(0),66,fill=False,lw=1.3,color='#ad2713',path_effects=[pe.Stroke(linewidth=2.6,foreground='white'),pe.Normal()]))
        for i,lab in enumerate('ERTAB'):
          x,y=xy[t,i]
          dx,dy=[[[(-9,-15),(10,-19),(0,-17),(-3,17),(0,-17)],[(-16,2),(-10,14),(1,-17),(-3,17),(0,-17)],[(-16,2),(-12,-12),(16,12),(-16,12),(-17,5)]],[[(-9,-15),(10,-19),(0,-17),(-3,17),(0,-17)],[(-15,12),(0,-17),(0,-17),(8,-16),(-9,-15)],[(-16,9),(0,-17),(0,-17),(9,-17),(-11,-16)]]][row][j][i]
          a.annotate(lab,xy=(x,y),xytext=(dx,dy),textcoords='offset points',ha='center',va='center',fontsize=8.4,color=['#ffe575','#9ad2ff','#ff9c83','#97ffc4','#ffffff'][i],bbox=dict(fc=ink,ec='none',pad=1),arrowprops=dict(arrowstyle='-',lw=.68,color=ink,shrinkB=4,shrinkA=0))
        msg=[['E  %.1f m/s'%z[t]['v'][0],'尾车跟随左转','T、A 接触'],['E  %.1f m/s'%z[t]['v'][0],'尾车减速让行','T、A 分离']][row][j]
        a.text(.98,.941,msg,transform=a.transAxes,color='white',bbox=dict(fc=color,ec='none',pad=1.4),ha='right',va='center',fontsize=8.0)
        if not row:f.text(.198+j*.321,.969,['（a）接近路口　3.40 s','（b）左转让行　6.00 s','（c）交汇结果　7.30 s'][j],ha='center',va='center',c=ink,fontsize=9.1)
 f.text(.51,.037,'E　自车　　 R　后车　　 T　尾车　　 A、B　对向直行车　　 短线为已行轨迹',color=ink,ha='center',va='center',fontsize=8.7)
 for ext in ['svg','pdf','png']:f.savefig(root/'figures'/('fig10.'+ext),dpi=410)
 im=Image.open(root/'figures'/'fig10.png');im.thumbnail((1110,600));im.save('/tmp/figure27.png')
if __name__=='__main__':plate()
