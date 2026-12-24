"""Build aggregate-only visualizations and sentiment provenance tables."""
import os,json,csv
from pathlib import Path
P=Path(__file__).parent
V=Path('docs/reviewer_revision/figures')
V.mkdir(exist_ok=True,parents=True)
os.environ['MPLCONFIGDIR']=str(Path('private/phase4/mpl').resolve())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
def read(path):return json.loads(Path(path).read_text(encoding='utf8'))
def save(name,title,caption):
    ax=plt.gca();fig=ax.figure
    ax.set_title(title,loc='left',fontsize=14,pad=16,fontweight='bold',color='#14384b')
    ax.spines[:].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.text(.02,.015,caption,fontsize=9,color='#334e5c')
    fig.tight_layout(rect=(0,.05,1,.99));fig.savefig(V/(name+'.png'),dpi=150);plt.close(fig)
aux=read('sentriformer/wsp_runs/data/aux_data_report.json')
audit=read(P/'leakage_report.json')
rows=[]
for s in ('train','val','test'):
    d=aux['sentiment_'+s]
    def add(origin,n,counts,version='archived',unlabelled=0):
        row=dict(version=version,split=s,origin=origin,n=n,unlabelled=unlabelled,unlabelled_share=unlabelled/n)
        for label,v in zip(['negative','neutral','positive'],counts):
            row[label]=v;row[label+'_share']=v/n if v!=None else None
        rows.append(row)
    add('all',d['rows'],[d['label_counts'][str(i)] for i in range(3)])
    m=read('sentriformer/wsp_runs/eval_full/T4d_'+s+'/metrics.json')['sentiment'] if s!='train' else {}
    for origin,n in d['origin_counts'].items():
        if origin.startswith('distilled'):add(origin,n,[None,0,None])
    for origin,n in [('distilled',d['rows']-d['origin_counts']['goemotions_human']),('goemotions_human',d['origin_counts']['goemotions_human'])]:
        counts=[m[origin]['per_class'][k]['support'] for k in ['negative','neutral','positive']] if m else [None,0 if origin=='distilled' else d['label_counts']['1'],None]
        if m:assert sum(counts)==n
        add(origin,n,counts)
    for src,stats in audit['canonical']['counts'].items():
        add(src,stats[s],[0,0,0],'reconstructed',stats[s])
with (P/'sentiment_distribution.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
colors=['#135772','#1b897f','#d3803e']
for task in ('routing','csat'):
    with (P/(task+'_distribution.csv')).open() as f:data=sorted(csv.DictReader(f),key=lambda r:int(r['train']))
    fig,ax=plt.subplots(figsize=(10,11 if task=='routing' else 4))
    names=[r['label'] for r in data];values=[int(r['train']) for r in data]
    bars=ax.barh(names,values,color=[colors[2] if float(r['historical_recall'])==0 else colors[0] for r in data])
    if task=='routing':ax.set_xscale('log');ax.set_xlim(.7,max(values)*5)
    else:ax.set_xlim(0,max(values)*1.15)
    ax.bar_label(bars,labels=[f'{v:,}' for v in values],padding=4,fontsize=8);ax.tick_params(labelsize=8)
    save(task,('Routing queues · logarithmic scale' if task=='routing' else 'CSAT ratings · one to five stars'),'Reconstructed train counts. Orange marks zero recall in the separate historical T4d test.')
fig,ax=plt.subplots(figsize=(8,4))
src=audit['canonical']['counts'];vals=[sum(v.values()) for v in src.values()]
bars=ax.barh(list(src),vals,color=colors[0]);ax.bar_label(bars,labels=[f'{v:,}' for v in vals],padding=5)
ax.set_xlim(0,max(vals)*1.25);save('sources','Reconstructed corpus by source','Each canonical row counted once across all splits.')
for typ,keys,names in [('sentiment',['negative','neutral','positive'],['Negative','Neutral','Positive']),('provenance',['distilled','goemotions_human'],['Binary teacher','Human GoEmotions'])]:
    fig,ax=plt.subplots(figsize=(8,3.8));offset=np.zeros(3);splits=['train','val','test']
    for j,k in enumerate(keys):
        vals=np.array([next(r[k+'_share'] for r in rows if r['split']==s and r['origin']=='all') if typ=='sentiment' else next(r['n'] for r in rows if r['split']==s and r['origin']==k)/aux['sentiment_'+s]['rows'] for s in splits])*100
        ax.barh(splits,vals,left=offset,color=colors[j],label=names[j]);offset+=vals
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.1),ncol=3,frameon=False)
    save(typ,'Historical '+typ+' shares (%)','Original auxiliary report only. Reconstructed rows do not contain sentiment labels.')
t=read(P/'token_statistics.json')
fig,ax=plt.subplots(figsize=(9,4.6))
for j,(s,h) in enumerate(t['histogram'].items()):
    v=np.array(list(map(int,h)));counts=np.array(list(h.values()))
    ax.hist(np.minimum(v,1024),bins=np.arange(0,1057,32),weights=counts,histtype='step',linewidth=2,label=s,color=colors[j])
ax.set_yscale('log');ax.axvline(512,color='#983535',ls='--');ax.legend(frameon=False)
save('tokens','Pretraining sequence length · log record count','Raw BPE lengths, 32-token bins. Last bin includes 1,024 or more. Dashed line marks 512.')
print('six charts complete')
