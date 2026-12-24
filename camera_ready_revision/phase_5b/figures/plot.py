from pathlib import Path
import os,json,numpy as np
R=Path(__file__).resolve().parents[1]
os.environ['MPLCONFIGDIR']=str(Path('private/phase5b/mpl').resolve())
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
def read(name):return json.loads((R/'results'/(name+'.json')).read_text())
s=read('statistics')['stats'];grad=read('gradients')
blue='#234968';green='#087F78';red='#BD5142'
plt.rcParams.update({'font.size':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#A3B3C3','axes.labelcolor':blue,'text.color':blue,'axes.titleweight':'bold','axes.titlecolor':blue,'pdf.fonttype':42,'figure.constrained_layout.use':True})
def export(fig,name):
    for ext in ['pdf','png']:fig.savefig(R/'figures'/(name+'.'+ext),dpi=240,bbox_inches='tight')
    plt.close(fig)
names=['E0','E1','E2_0.80','E3','E4','E5','E6','E7_0.25','E7_0.50','E7_0.75']
tags=['Deployed','CE','Adjusted .80','Inv. sqrt','Balanced','Focal','CORAL','Hybrid .25','Hybrid .50','Hybrid .75']
def val(n,k):return s[n][k]['mean']
def chart(k,title,name,skip=False):
    fig,ax=plt.subplots(figsize=(6,3.6))
    a=names[1:] if skip else names
    y=np.arange(len(a))
    ax.barh(y,[val(n,k) for n in a],xerr=[s[n][k]['sd'] or 0 for n in a],color=[green if n in ('E2_0.80','E6') else blue for n in a],capsize=2)
    ax.set_yticks(y,tags[1:] if skip else tags);ax.invert_yaxis()
    ax.set_title(title,loc='left');ax.grid(axis='x',alpha=.13)
    ax.set_xlabel('Mean ± seed SD'+('   ·   adjustment reuses CE fit' if skip else '   ·   deployed head measured once'))
    export(fig,name)
for k,title,name,skip in [('macro_f1','CSAT validation · macro F1','methods',False),('mae','Mean absolute error in stars','ordinal_error',False),('seconds','Head fitting time (seconds)','time',True),('MiB','Peak allocated GPU memory (MiB)','memory',True)]:chart(k,title,name,skip)
fig,ax=plt.subplots(figsize=(6,3))
for i,n in enumerate(names[1:]):
    ax.scatter([i]*3,[r['macro_f1'] for r in read('csat') if r['arm']==n],color=[green,blue,red],s=24)
ax.set_xticks(range(9),tags[1:],rotation=27,ha='right');ax.set_title('Validation macro F1 by seed · 0, 42, 123',loc='left')
for c,seed in zip([green,blue,red],[0,42,123]):ax.scatter([],[],color=c,label=seed)
ax.legend(ncol=3,frameon=False,loc='upper right')
export(fig,'seeds')
mini=json.loads((R.parent/'phase_5a/csat_results.json').read_text())['validation']
fig,ax=plt.subplots(figsize=(6,3))
ix=np.arange(5)
for d,v,c,l in [(-.18,[mini[i]['macro_f1'] for i in [0,1,3,5,6]],blue,'MiniLM · seed 486'),(.18,[val(n,'macro_f1') for n in ['E1','E2_0.50','E3','E5','E6']],green,'T5a · three seeds')]:
    ax.bar(ix+d,v,.35,color=c,label=l)
ax.set_xticks(ix,['CE','Adjusted .50','Inv. sqrt','Focal','CORAL']);ax.set_ylim(0,.44);ax.legend(ncol=2,frameon=False);ax.set_title('Frozen features · descriptive validation macro F1',loc='left')
export(fig,'encoders')
tau=[n for n in s if n.startswith('E2')]
x=[float(n[3:]) for n in tau]
fig,axes=plt.subplots(2,3,figsize=(9,4.8))
for ax,k,title in zip(axes.flat,['accuracy','macro_f1','two_precision','two_recall','balanced','mae'],['Accuracy','Macro F1','Two-star precision','Two-star recall','Balanced accuracy','MAE']):
    ax.plot(x,[val(n,k) for n in tau],'.-',color=green);ax.axvline(.8,color=red,ls=':',lw=1)
    ax.set_title(title,loc='left');ax.set_xlabel('Adjustment τ')
export(fig,'sensitivity')
fig,ax=plt.subplots(figsize=(5.5,3.4))
ax.plot([val(n,'two_recall') for n in tau],[val(n,'two_precision') for n in tau],'.-',color=blue,label='Adjustment sweep')
for n in ['E3','E4','E6','E2_0.80']:
    ax.scatter(val(n,'two_recall'),val(n,'two_precision'),label=tags[names.index(n)])
ax.set(xlabel='Recall',ylabel='Precision',title='Two-star operating points · 17 validation cases')
ax.legend(frameon=False,bbox_to_anchor=(1,1));export(fig,'precision_recall')
fig,axes=plt.subplots(1,3,figsize=(9,3))
for ax,n in zip(axes,['E0','E2_0.80','E6']):
    cm=np.array(val(n,'matrix'));cm=cm/cm.sum(1,keepdims=True)
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=1)
    for (i,j),v in np.ndenumerate(cm):ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if v>.55 else blue,fontsize=8)
    ax.set_xticks(range(5),range(1,6));ax.set_yticks(range(5),range(1,6));ax.set(xlabel='Predicted stars',ylabel='Survey stars',title=tags[names.index(n)])
export(fig,'confusion')
fig,ax=plt.subplots(figsize=(7,3.6))
layers=['shared','embedding','1','2','3','4']
pairs=list(grad['summary']['shared'])
a=np.array([[grad['summary'][k][p]['frequency'] for k in layers] for p in pairs])
ax.imshow(a,cmap='RdBu_r',vmin=0,vmax=1,aspect='auto')
for (i,j),v in np.ndenumerate(a):ax.text(j,i,f'{v:.0%}',ha='center',va='center',color='white' if abs(v-.5)>.3 else '#142332')
ax.set_xticks(range(6),['All','Tokens','Layer 1','Layer 2','Layer 3','Layer 4']);ax.set_yticks(range(6),pairs)
ax.set_title('Negative gradient cosine frequency · 24 batch draws',loc='left')
export(fig,'conflict')
fig,axes=plt.subplots(1,2,figsize=(7.5,3.4))
for ax,key in zip(axes,['norm','loss']):
    arr=[r['shared']['norm'] if key=='norm' else r['loss'] for r in grad['draws']]
    ax.boxplot([[r[k] for r in arr] for k in arr[0]],patch_artist=True,boxprops={'facecolor':'#9ad6ce'},medianprops={'color':blue})
    ax.set_xticks(range(1,5),list(arr[0]),rotation=22)
    ax.set_title('Shared gradient norm' if key=='norm' else 'Unscaled task loss')
export(fig,'gradient_norms_losses')

