from pathlib import Path
import numpy as np,json,sys,collections,os
from scipy.stats import binomtest
import pyarrow.parquet as pq
sys.path.insert(0,'camera_ready_revision/phase_4')
from sample_frame import key
R=Path(__file__).resolve().parents[1];D=R/'results';P=Path('private/phase5c')
B=R.parent/'phase_5b';seeds=[0,42,123]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
fields=['accuracy','macro_f1','balanced','two_precision','two_recall','two_f1','mae','qwk','seconds','MiB']
def agg(rows):
    return {k:[float(np.mean([r[k] for r in rows])),float(np.std([r[k] for r in rows],ddof=1))] for k in fields}
def metrics(C):
    n=C.sum((-2,-1))
    a=C.sum(-1);b=C.sum(-2);tp=C.diagonal(axis1=-2,axis2=-1)
    return np.stack([tp.sum(-1)/n,(2*tp/(a+b).clip(1)).mean(-1),tp[...,1]/a[...,1].clip(1)],-1)
def replicate(pred,y,groups,arms):
    _,idx=np.unique(groups,return_inverse=True)
    n=idx.max()+1
    rng=np.random.default_rng(486)
    out={k:[] for k in arms}
    # Same multinomial cluster draws for all arms and seeds.
    cats={k:[(y*5+pred[k+'_'+str(seed)]) for seed in seeds] for k in arms}
    for i in range(1000):
        w=np.bincount(rng.integers(0,n,n),minlength=n)[idx]
        for k in arms:
            c=np.array([np.bincount(z,weights=w,minlength=25).reshape(5,5) for z in cats[k]])
            out[k].append(metrics(c).mean(0))
    return {k:np.array(v) for k,v in out.items()}
def ci(v):return np.percentile(v,[2.5,97.5],axis=0).T.tolist()
def holm(p):
    order=sorted(p,key=p.get);v=0;out={}
    for i,k in enumerate(order):
        v=max(v,min(1,p[k]*(len(p)-i)));out[k]=v
    return out
arms=['E1','E2_0.80','E3','E4','E5','E6','E7_0.25','E7_0.50','E7_0.75']
mini=read(D/'minilm.json');sf=read(B/'results/csat.json')
m=np.load(P/'mini.npz');s=np.load('private/phase5b/preds.npz');y=s['y']
rows=pq.read_table('private/phase5a/val.parquet').to_pylist()
assert len({r['group_id'] for r in rows})==len(rows)
groups=[key(r['text']).hex() for r in rows]
train={key(r['text']) for r in pq.read_table('private/phase5a/train.parquet').to_pylist()}
print('val clusters, normalized overlap',len(set(groups)),sum(key(r['text']) in train for r in rows))
t=replicate(m,y,groups,arms);u=replicate(s,y,groups,arms)
paired={};pvals={}
for arm in arms:
    paired[arm]={name:agg([r for r in allrows if r['arm']==arm]) for name,allrows in [('MiniLM',mini),('T5a',sf)]}
    paired[arm]['T5a_minus_MiniLM']=ci(u[arm]-t[arm])
    # Paired exact McNemar per seed on singleton clusters only.
    mask=np.array([collections.Counter(groups)[g]==1 for g in groups]) if arm=='E1' else mask
    for seed in seeds:
        k=arm+'_'+str(seed);a=(m[k]==y)&mask;b=(s[k]==y)&mask
        n=int((a!=b).sum())
        pvals[k]=binomtest(int((a&~b).sum()),n).pvalue if n else 1.
cv=read(D/'cv.json');o=np.load(P/'cv.npz');cl=np.load(P/'clusters.npy')
assert len(set(zip(cl,o['fold'])))==len(set(cl))
cvarms=['E1','E2_0.80','E3','E6']
samples=replicate(o,o['y'],cl,cvarms)
folds=[];ranks=[]
for f in range(1,6):
    g={a:agg([r for r in cv if r['fold']==f and r['arm']==a]) for a in cvarms}
    ranks.append(sorted(g,key=lambda a:(-g[a]['macro_f1'][0],g[a]['mae'][0])))
    folds.append(g)
summary={a:dict(folds=agg([{k:g[a][k][0] for k in fields} for g in folds]),ci=ci(samples[a]),delta_CE=ci(samples[a]-samples['E1']),wins=sum(r[0]==a for r in ranks)) for a in cvarms}
for a,r in summary.items():print(a,r['folds']['macro_f1'],r['folds']['two_recall'],r['wins'],r['ci'])
for a,r in paired.items():print(a,round(r['MiniLM']['macro_f1'][0],4),round(r['T5a']['macro_f1'][0],4))
result=dict(order=['accuracy','macro_f1','two_recall'],paired=paired,validation_clusters=len(set(groups)),overlap=sum(key(r['text']) in train for r in rows),holm_mcnemar=holm(pvals),cv=summary,ranks=ranks,fold_stats=folds)
(D/'comparisons.json').write_text(json.dumps(result,indent=2))
def fmt(r):return ' | '.join(f'{r[k][0]:.4f} ± {r[k][1]:.4f}' for k in fields)
header='| Method | Encoder | '+' | '.join(fields)+' |\n|'+'---|'*(len(fields)+2)
(R/'matched_encoder_comparison/table.md').write_text('# Validation means ± seed SD\n\n'+header+'\n'+'\n'.join(f'| {a} | {name} | {fmt(r[name])} |' for a,r in paired.items() for name in ['MiniLM','T5a'])+'\n',encoding='utf8')
(R/'csat_cross_validation/table.md').write_text('# Training-only held-out folds · mean ± SD of fold means\n\n'+header+'\n'+'\n'.join(f'| {a} | T5a | {fmt(r["folds"])} |' for a,r in summary.items())+'\n',encoding='utf8')

