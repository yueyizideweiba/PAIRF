"""Render action scores from one decision in the six-car CARLA log."""
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

here = Path(__file__).resolve().parent
with gzip.open(here.parent / 'pairf/examples/weak47/lean.json.gz') as f:
    row = json.load(f)['log'][30]
assert row['step'] == 30
info = row['info']
actions = np.array(info['actions']).reshape(3, 6, 3)
scores = np.array(info['by_pair']).reshape(3, 6, -1)
allowed = np.array(info['allowed']).reshape(3, 6)
chosen = divmod(info['k'], 6)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.55))
ink = '#142f46'
fig.subplots_adjust(left=.112, right=.987, top=.78, bottom=.278, wspace=.275)
for j, (ax, title, color) in enumerate(zip(axes, ['E–X   /   Lead vehicle', 'E–Y   /   Rear-left vehicle'], ['#a43924', '#135c91'])):
    cmap = LinearSegmentedColormap.from_list('pair', ['#f5f8fa', color])
    cmap.set_bad('#e1e5e8')
    ax.imshow(np.ma.array(scores[:,:,j], mask=~allowed), cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.set_title(title, loc='left', color=color, fontsize=15, fontweight='bold', pad=14)
    ax.set_xticks(range(6), [f'{v:g}' for v in actions[0,:,1]])
    ax.set_yticks(range(3), ['Stay', 'Left', 'Right'])
    ax.tick_params(length=0, pad=7, colors=ink, labelsize=11)
    ax.spines[:].set_visible(False)
    for r, c in np.ndindex(allowed.shape):
        v = scores[r,c,j]
        ax.text(c, r, f'{v:.3f}' if allowed[r,c] else '×', ha='center', va='center',
                color='white' if allowed[r,c] and v>.58 else ink, fontsize=11,
                fontweight='bold' if (r,c)==chosen else 'normal')
        ax.add_patch(plt.Rectangle((c-.5,r-.5),1,1,ec='white',fill=False,lw=2))
    r,c = chosen
    ax.add_patch(plt.Rectangle((c-.46,r-.46),.92,.92,ec='#ecad19',fill=False,lw=3))
fig.text(.112,.06,'Brake request (m/s²)', color=ink, fontsize=12)
fig.text(.61,.06,'×  Excluded', color=ink, fontsize=11)
fig.text(.80,.06,'Selected action', color=ink, fontsize=11)
fig.add_artist(plt.Rectangle((.769,.061),.021,.036,fill=False,ec='#ecad19',lw=2,transform=fig.transFigure))
fig.savefig(here/'media/choices.png',dpi=160,facecolor='white')
