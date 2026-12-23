"""Camera-ready sensitivity figure from recovered action and replay counts."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager

HERE = Path(__file__).resolve().parent

def plot(source=HERE, destination=HERE, font=Path.home()/'.fonts/simsun.ttc'):
    if font.is_file():
        fontManager.addfont(str(font))
    mpl.rcParams.update({'font.family':'SimSun', 'pdf.fonttype':42, 'svg.fonttype':'path',
                          'svg.hashsalt':'pairf-physics', 'axes.unicode_minus':False,
                          'mathtext.fontset':'custom','mathtext.rm':'SimSun','mathtext.it':'SimSun','mathtext.bf':'SimSun', 'font.size':8.4})
    d = pd.read_csv(source/'friction.csv')
    b = pd.read_csv(source/'budget.csv')
    f, axes = plt.subplots(1,3,figsize=(176/25.4,2.07))
    f.subplots_adjust(left=.071, right=.987, bottom=.286, top=.804, wspace=.398)
    specs = [('primary','main','主样本','o','-','#196658'),
             ('site','held','异地样本','s','--','#ad492e'),
             ('extra','extra','追加样本','^','-.','#3d537a')]
    for g,k,label,mark,style,color in specs:
        z = b[(b.group == k)&(b.cost == .008)].sort_values('budget')
        q = d[(d.group == g)&(d.bx == 6.)&(d.ly == 3.5)&(d.cost == 'utilization')
                 &d.mu.isin([.30,.35,.40,.45,.50,.55,.60,.65,.72])].sort_values('mu')
        assert len(z) == 5 and len(q) == 9
        for ax, x, y in zip(axes, [z.budget, q.mu, q.mu],
                              [100*z.changed/z.n, q.per_origin, 100*q.hit/q.n]):
            ax.plot(x, y, style, marker=mark, label=label, color=color, mec=color,
                    mfc='white' if g!='site' else color, ms=3.9, lw=1.1, mew=.92)
    for i, ax in enumerate(axes):
        ax.set(ylim=[(3.5,14.5),(4.5,17.6),(.84,4.53)][i],
               yticks=[[4,6,8,10,12,14],[5,8,11,14,17],[1,2,3,4]][i])
        if i==0:
            ax.set(xlim=(.004,.106), xticks=[.01,.05,.1])
            ax.set_xticks([.025,.075],minor=True)
            ax.tick_params(which="minor",direction="in",length=1.9,width=.5)
            ax.set_xticklabels([r'$'+x+r'$' for x in ['0.01','0.05','0.10']])
        else:
            ax.set(xlim=(.28,.75), xticks=[.30,.40,.50,.60,.72])
            ax.set_xticklabels([r'$'+x+r'$' for x in ['0.30','0.40','0.50','0.60','0.72']])
        ax.tick_params(direction='in',length=2.7,width=.56,pad=3.2,labelsize=8.15)
        ax.grid(axis='y',color='#d5d8dc',lw=.38,ls=(0,(3,3)))
        ax.set_ylabel(['干预率 / %','每起点可行动作数','接触率 / %'][i],size=8.85,labelpad=2.2)
        ax.set_xlabel(['(a)  风险预算 '+r'$\varepsilon$','(b)  附着系数 '+r'$\mu$',
                       '(c)  附着系数 '+r'$\mu$'][i], size=9.2,labelpad=4.2)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_linewidth(.65)
    f.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.53,1.045),
             frameon=False,ncol=3,fontsize=9.25,handlelength=2.75,handletextpad=.65,columnspacing=2.9)
    destination.mkdir(exist_ok=True,parents=True)
    for ext in ('svg','pdf','png'):
        metadata={'CreationDate':None} if ext=='pdf' else {'Date':None} if ext=='svg' else {}
        f.savefig(destination/f'sweep17.{ext}',dpi=445,metadata=metadata)
    plt.close(f)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=HERE)
    p.add_argument('--out', type=Path, default=HERE)
    p.add_argument('--font', type=Path, default=Path.home()/'.fonts/simsun.ttc')
    args=p.parse_args()
    plot(args.source,args.out,args.font)
