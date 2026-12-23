"""Plot grouped empirical coverage and the accompanying contact-warning trade-off."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import fontManager
import numpy as np,pandas as pd
import sys
here=Path(__file__).resolve().parent if len(sys.argv)==1 else Path(sys.argv[1])
font=Path.home()/'.fonts/simsun.ttc'
if font.exists():fontManager.addfont(str(font))
mpl.rcParams.update({'font.family':'SimSun','svg.fonttype':'path','axes.unicode_minus':False,
                     'svg.hashsalt':'PAIRF-gap','pdf.fonttype':42,'mathtext.fontset':'stix','font.size':8.6})
c=pd.read_csv(here/'coverage.csv').query("subset=='all' and dataset=='all'").set_index('part')
f,axs=plt.subplots(1,3,figsize=(176/25.4,1.97))
f.subplots_adjust(left=.062,right=.987,bottom=.259,top=.805,wspace=.33)
table=[]
for lab,mark,style,color,part,offset in [('主样本','o','-','#196658','main',-.055),('留出样本','s','--','#ad492e','site',0),('追加录像','^','-.','#3d537a','extra',.055)]:
    z=c.loc[part]
    vals=np.array([[100*z['coverage_'+k],100*z['missed_contacts_'+k]/z.truth_contact,100*z['false_alerts_'+k]/(z.n-z.truth_contact)] for k in ('0','q','30')])
    for i,ax in enumerate(axs):
        ax.plot(np.arange(3)+offset,vals[:,i],style,marker=mark,color=color,label=lab,mec=color,mfc='white' if part!='site' else color,lw=1.1,ms=4.2,mew=1.,zorder=4)
    table.extend([(part,k,*row) for k,row in zip(('0','q','30'),vals)])
pd.DataFrame(table,columns=['part','buffer','coverage_pct','false_negative_pct','false_positive_pct']).to_csv(here/'indicators.csv',index=False)
for i,ax in enumerate(axs):
    ax.set(xlim=(-.32,2.32),xticks=[0,1,2],xticklabels=['0 m',r'分组修正','0.30 m'],
           ylim=[(84,101),(-.3,10),(1,3.6)][i],yticks=[[85,90,95,100],[0,2,4,6,8,10],[1,1.5,2,2.5,3,3.5]][i])
    ax.set_xlabel(['(a)  间隙下界覆盖率 / %','(b)  接触漏报率 / %','(c)  接触误报率 / %'][i],fontsize=9.2,labelpad=4.)
    ax.tick_params(axis='both',direction='in',length=2.85,width=.56,pad=3.3,labelsize=8.6)
    ax.grid(axis='y',color='#d5d8dc',lw=.46,ls=(0,(3,3)),zorder=1)
    ax.spines[['top','right']].set_visible(False)
    ax.spines[['bottom','left']].set_linewidth(.65)
f.legend(*axs[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,1.042),frameon=False,ncol=3,fontsize=9.25,handlelength=2.75,handletextpad=.65,columnspacing=2.9)
for ext in ['svg','pdf','png']:
    f.savefig(here/f'gap.{ext}',dpi=430,metadata={'Date':None} if ext=='svg' else {'CreationDate':None} if ext=='pdf' else {})
