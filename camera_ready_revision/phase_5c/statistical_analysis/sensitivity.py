import sys,json,os,numpy as np
from pathlib import Path
from sklearn.metrics import f1_score
import pyarrow.parquet as pq
sys.path.insert(0,'camera_ready_revision/phase_4')
from sample_frame import key
R=Path(__file__).resolve().parents[1]
O=Path('private/phase5c')
out=R/'results'
def read(p):return json.loads(p.read_text())
train={key(x) for x in pq.read_table('private/phase5a/train.parquet',columns=['text'])['text'].to_pylist()}
val=pq.read_table('private/phase5a/val.parquet')['text'].to_pylist()
keep=np.array([key(x) not in train for x in val])
s=np.load('private/phase5b/preds.npz')
m=np.load(O/'mini.npz')
y=s['y'][keep]
results=read(out/'comparisons.json')
a=dict(n=len(y),stars=np.bincount(y,minlength=5).tolist(),methods={})
for arm in results['paired']:
    a['methods'][arm]={}
    for name,d in [('MiniLM',m),('T5a',s)]:
        scores=[f1_score(y,d[arm+'_'+str(seed)][keep],average='macro') for seed in (0,42,123)]
        a['methods'][arm][name]=[np.mean(scores),np.std(scores,ddof=1)]
print(a['n'],a['stars'],a['methods']['E3'],a['methods']['E2_0.80'])
(out/'sensitivity.json').write_text(json.dumps(a,indent=2))
os.environ['MPLCONFIGDIR']=str(O/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
names=['E1','E2_0.80','E3','E4','E5','E6','E7_0.25','E7_0.50','E7_0.75']
labels=['CE','Prior .80','Inv. sqrt','Balanced','Focal','CORAL','Hybrid .25','Hybrid .50','Hybrid .75']
for model,color,shift in [('MiniLM','#1A8881',-.15),('T5a','#254974',.15)]:
    x,sd=np.array([results['paired'][k][model]['macro_f1'] for k in names]).T
    axes[0].errorbar(x,np.arange(9)+shift,xerr=sd,color=color,fmt='o',capsize=3,label=model)
axes[0].set_yticks(range(9),labels);axes[0].invert_yaxis();axes[0].legend(loc='lower right')
axes[0].set(title='Fixed validation · three head seeds',xlabel='Macro F1 ± seed SD')
for arm,label,c in zip(['E1','E2_0.80','E3','E6'],['CE','Prior .80','Inv. sqrt','CORAL'],['#626C76','#CE693D','#1A8881','#254974']):
    axes[1].plot(range(1,6),[g[arm]['macro_f1'][0] for g in results['fold_stats']],marker='o',label=label,color=c)
axes[1].set(title='Grouped cross-validation · training only',xlabel='Held-out fold',ylabel='Mean macro F1',xticks=range(1,6))
axes[1].legend(ncol=2,loc='lower center');axes[1].set_ylim(.32,.47)
for ax in axes:ax.grid(alpha=.15);ax.spines[['right','top']].set_visible(False)
for ext in ['pdf','png']:fig.savefig(R/'figures'/('matched_cv.'+ext),dpi=220)

