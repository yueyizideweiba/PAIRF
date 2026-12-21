from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
def keylines(f,items,x=.5,y=.112,sz=8.0):
    handles=[Line2D([0,1],[0,0],color=c,ls=sty,lw=1.48,solid_capstyle='round',path_effects=[pe.withStroke(linewidth=2.18,foreground='#3b5059')],label=text) for text,c,sty in items]
    f.legend(handles=handles,loc='center',bbox_to_anchor=(x,y/f.get_figheight()),ncol=len(items),handlelength=2.42,handletextpad=.52,columnspacing=1.42,fontsize=sz,borderpad=0)
