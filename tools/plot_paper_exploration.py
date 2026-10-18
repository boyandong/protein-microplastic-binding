"""Plot frozen evidence without performing new experiments."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'outputs/paper_freeze/exploration_v1'
FIG = OUT/'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
comp = json.loads((OUT/'composition_results.json').read_text(encoding='utf-8'))
p1 = json.loads((OUT/'P1_results.json').read_text(encoding='utf-8'))
fig, axes = plt.subplots(1,2,figsize=(10,4.7),gridspec_kw={'width_ratios':[1.5,1]})
colors = ['#16697a','#c98d32','#8b719c','#829195']
for j,(m,label) in enumerate([('ESM','ESM'),('composition_same_body','Composition: same body'),('composition_capacity_control','Composition: matched head'),('ridge','Linear composition')]):
    ys = [comp['cohorts'][c]['metrics'][m]['equal_material_Spearman'] for c in ('A','B')]
    axes[0].plot([0,1],ys,'o-',color=colors[j],label=label,lw=1.5)
    if j == 0:
        for x,y in zip([0,1],ys): axes[0].annotate(f'{y:.4f}',(x,y),xytext=(6,3),textcoords='offset points',fontsize=8)
axes[0].set(xlim=(-.25,1.4),ylim=(.70,.80),xticks=[0,1],xticklabels=['Cohort A','Cohort B'],ylabel='Mean within-material Spearman',title='A  Main model vs composition controls\n100k training records; four materials')
axes[0].legend(loc='upper center',bbox_to_anchor=(.5,-.16),fontsize=8,frameon=False,ncol=2)
for i,m in enumerate(['LSTM','ESM']):
    val=p1[m]['ensemble']['Spearman']
    axes[1].bar(i,val,width=.6,color=['#a65b40','#16697a'][i])
    axes[1].text(i,val+.003,f'{val:.4f}',ha='center')
axes[1].set(xticks=[0,1],xticklabels=['LSTM','ESM'],ylim=(0,.85),ylabel='PS test Spearman',title='B  Completed small PS comparison\n10k training records; separate experiment')
axes[1].text(.5,.10,'ESM - LSTM = -0.0317\n95% conditional interval:\n[-0.0496, -0.0123]',ha='center',va='center',fontsize=9,bbox=dict(facecolor='white',edgecolor='none',alpha=.90))
for ax in axes: ax.spines[['top','right']].set_visible(False); ax.grid(axis='y',alpha=.15); ax.set_axisbelow(True)
fig.subplots_adjust(bottom=.26,wspace=.40,top=.82)
fig.text(.5,.025,'Simulation targets only. Panels use different training sets and must not be compared as one leaderboard.',ha='center',fontsize=9)
for ext in ('png','pdf'): fig.savefig(FIG/f'01_simulation_comparisons.{ext}',dpi=180)
plt.close(fig)

rows=list(csv.DictReader((OUT/'candidate_pool_and_scores.csv').open(encoding='utf-8-sig')))
rows.sort(key=lambda r:int(r['whole_sequence_mean_rank']))
fig,ax=plt.subplots(figsize=(11,7))
views=[('whole_sequence_mean_rank','Whole sequence (primary)','#16697a',-.18),('mean_all_stride1_isolated12mer_scores_rank','All 12mer windows (diagnostic)','#c98d32',0),('mean_noCP_isolated12mer_scores_diagnostic_only_rank','No-C/P windows (diagnostic)','#8b719c',.18)]
ys=np.arange(len(rows))
c0=next(i for i,r in enumerate(rows) if r['id']=='C0HKC5_repository104')
ax.axhspan(c0-.45,c0+.45,color='#eaf3f4',zorder=0)
for key,label,color,offset in views: ax.scatter([int(r[key]) for r in rows],ys+offset,color=color,s=30,label=label,zorder=3)
ax.set(yticks=ys,yticklabels=[r['id'] for r in rows],xticks=range(1,15),xlim=(.5,14.5),xlabel='Rank within the same fixed 14-entry reference pool (lower is earlier)',title='C0 exploratory priority depends on the scoring view\nWhole-sequence and all-window ranks: 4/14; no-C/P diagnostic: 11/14')
ax.invert_yaxis(); ax.grid(axis='x',alpha=.18); ax.spines[['top','right']].set_visible(False)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=1,frameon=False,fontsize=9)
fig.subplots_adjust(left=.30,right=.97,bottom=.25,top=.86)
fig.text(.5,.035,'Related variants and diagnostic constructs are retained. This is not an adsorption probability or a blind discovery.',ha='center',fontsize=9)
for ext in ('png','pdf'): fig.savefig(FIG/f'02_complete_reference_pool.{ext}',dpi=180)
plt.close(fig)
print('Two figures saved as PNG and PDF; existing scores only.')
