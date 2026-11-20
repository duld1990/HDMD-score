#!/usr/bin/env python3
"""Editable reconstruction of the current Figure 7A schematic."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
out=Path(__file__).resolve().parents[3]/'figures'/'Fig7'/'7'/'res'/'7A';out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(8,4.5));ax.set_xlim(0,10);ax.set_ylim(0,6);ax.axis('off')
labels=['Syllable duration','Hub shifts','Transition complexity'];colors=['#7564ff','#268cb6','#245c0d']
for y,label,color in zip([4.5,2.9,1.3],labels,colors):
 ax.add_patch(Rectangle((.2,y-.5),4.1,1,fc='#d6f3fa',ec=color,lw=2))
 ax.text(2.25,y,label,ha='center',va='center',color=color,fontsize=14)
 ax.plot([4.3,5.2],[y,y],color='black',lw=2)
ax.plot([5.2,5.2],[1.3,4.5],color='black',lw=2)
ax.annotate('',xy=(6,2.9),xytext=(5.2,2.9),arrowprops=dict(arrowstyle='->',lw=2))
ax.add_patch(Rectangle((6,2.4),3.6,1,fc='#ecc1f8',ec='#7564ff',lw=2))
ax.text(7.8,2.9,'Mouse HDMD score',ha='center',va='center',color='#7564ff',fontsize=14)
for ext in ['pdf','svg','png']:fig.savefig(out/f'7A.{ext}',dpi=300,bbox_inches='tight')
plt.close(fig)
