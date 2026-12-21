"""Draw a single, common-scale snapshot together with the measured time course."""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Rectangle

ROOT=Path(__file__).resolve().parent
font=Path(os.environ.get('SIMSUN',Path.home()/'.fonts'/'simsun.ttc'))
fm.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':fm.FontProperties(fname=font).get_name(),
                     'font.size':8.1,'pdf.fonttype':42,'axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'text.color':'#102538',
                     'axes.labelcolor':'#102538','xtick.color':'#102538','ytick.color':'#102538'})
dark='#243a4c'
mint='#006e68'
brick='#a64122'
cars=[np.array(Image.open(ROOT/'assets'/(name+'.png')))[:,::-1] for name in ['white','gold','blue']]
length=4.6

def main():
    df=pd.read_csv(ROOT/'trajectories.csv')
    df=df[df.event==8676]
    pair=df[df['mode']=='pairf']
    real=df[df['mode']=='driver']
    fig=plt.figure(figsize=(6.4,1.99))
    for i,data in enumerate((real,pair)):
        row=data.iloc[-1]
        front=row.xf
        a=fig.add_axes([.001,.511-.490*i,.598,.357])
        a.set_aspect('auto')
        a.set_xlim(-20.7,5.45)
        a.set_ylim(-2.37,2.37)
        a.axis('off')
        a.add_patch(Rectangle((-21,-2.37),27,4.74,facecolor='#394554',edgecolor='none'))
        for y in (-1.89,1.89):
            a.axhline(y,color='#f5f7f5',lw=.8)
        for pos,img in zip([row.xr-front-1.5*length,row.x-front-.5*length,.5*length],cars):
            h=img.shape[0]*length/img.shape[1]
            a.imshow(img,extent=[pos-.5*length,pos+.5*length,-h/2,h/2],
                     interpolation='lanczos',aspect='auto',zorder=2)
        for pos,txt in zip([row.xr-front-1.5*length,row.x-front-.5*length,.5*length],['R 223','自车 E','F 172']):
            a.text(pos,1.43,txt,fontsize=7.4,color='white',ha='center',va='center',zorder=3)
        a.text(.5*(row.xr+row.x)-length-front,0,'后距 %.2f m'%row.rear_gap,
               color='white',ha='center',va='center',fontsize=7.5)
        x0=row.x-front
        if i:
            a.plot([x0,x0,0,0],[-.9,-1.38,-1.38,-.9],color='#8bffdd',lw=1.2)
        else:
            a.plot([.5*x0]*2,[-1.47,1.12],color='#ff846a',lw=1.65,zorder=5)
        c=[brick,mint][i]
        a.text(.001,1.205,['(a)  原始记录','(b)  自车干预'][i],ha='left',va='center',
               transform=a.transAxes,fontsize=8.6,color=c)
        a.text(.488,1.205,'3.50 s    自车  %.2f m/s'%row.v,transform=a.transAxes,ha='center',va='center')
        a.text(.99,1.205,'前距 %.2f m'%row.front_gap,transform=a.transAxes,ha='right',va='center',color=c)
    a=fig.add_axes([.694,.211,.293,.661])
    a.set_xlim(1.55,3.59)
    a.set_ylim(-.12,8.35)
    a.set_xticks([1.6,2.3,2.9,3.5]);a.set_yticks([0,2,4,6,8])
    a.tick_params(labelsize=7.2,pad=1.5,length=2,width=.6)
    for s in a.spines.values():
        s.set_linewidth(.7);s.set_color(dark)
    a.grid(axis='y',color='#d5dfe3',linewidth=.5)
    a.set_ylabel('前向距离 / m',labelpad=1.5,fontsize=7.9)
    a.set_xlabel('标注起点后时间 / s',labelpad=1.1,fontsize=7.9)
    a.axvline(2.3,ls=(0,(2,2)),lw=.78,color='#566a76')
    a.text(2.35,7.35,'制动生效',fontsize=7.35,va='center',ha='left')
    for i,z in enumerate((real,pair)):
        z=z[z.t>=1.6]
        a.plot(z.t,z.front_gap,lw=1.2 if i else 1.8,ls=['-','--'][i],c=[brick,mint][i],
               marker=['o','s'][i],markevery=[0,7,11,15,19],ms=3.1 if i else 3.9,
               mfc='white',mew=.9,zorder=4)
    a.text(3.48,2.85,'干预',ha='right',c=mint,fontsize=7.4)
    a.text(2.99,.73,'原记录',ha='right',c=brick,fontsize=7.4)
    a.set_title('(c)  下发指令后前距变化',pad=5,fontsize=8.3)
    for ext in ('pdf','svg','png'):
        fig.savefig(ROOT/('nds8676.'+ext),dpi=400,facecolor='white')
    plt.close(fig)
if __name__=='__main__':
    main()
