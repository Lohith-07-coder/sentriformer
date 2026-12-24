from pathlib import Path
import numpy as np,json
R=Path(__file__).resolve().parents[1]
P=Path('private/phase5b')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
results=read(R/'results/csat.json')
names=list(dict.fromkeys(r['arm'] for r in results))
pred=np.load(P/'preds.npz')
y=pred['y']
keys=['accuracy','macro_f1','weighted_f1','balanced','two_precision','two_recall','two_f1','mae','qwk','seconds','MiB','precision','recall','f1','matrix','errors']
def aggregate(name):
    rows=[r for r in results if r['arm']==name]
    def stat(k):
        v=np.array([r[k] for r in rows])
        return dict(mean=v.mean(0).tolist(),sd=v.std(0,ddof=1).tolist() if len(rows)>1 else None)
    return {k:stat(k) for k in keys}
stats={name:aggregate(name) for name in names}
def score(name,k):return stats[name][k]['mean']
best=min([n for n in names if n!='E0'],key=lambda n:(-score(n,'macro_f1'),score(n,'mae'),-score(n,'accuracy')))
tau=[n for n in names if n.startswith('E2')]
def pareto(keys):
    x=np.array([[score(n,k) for k in keys] for n in tau])
    return [n for i,n in enumerate(tau) if not ((x>=x[i]).all(1)&(x>x[i]).any(1)).any()]
rng=np.random.default_rng(486)
idx=np.column_stack([rng.choice(np.where(y==i)[0],(2000,(y==i).sum()),replace=True) for i in range(5)])
def boot(p):
    pair=(5*y+p)[idx]+25*np.arange(len(idx))[:,None]
    c=np.bincount(pair.ravel(),minlength=25*len(idx)).reshape(-1,5,5)
    tp=np.diagonal(c,axis1=1,axis2=2)
    return np.stack([(2*tp/(c.sum(1)+c.sum(2))).mean(1),tp[:,1]/17,tp.sum(1)/len(y)],1)
def ci(a):return np.percentile(a,[2.5,97.5],axis=0).T.tolist()
boots={}
for name in names:
    boots[name]=np.mean([boot(pred[name+'_'+str(r['seed'])]) for r in results if r['arm']==name],0)
boots['LR']=boot(np.load(P/'csat_LR.npy'))
for name in names:
    stats[name]['bootstrap']=ci(boots[name])
    stats[name]['paired_vs_CE']=ci(boots[name]-boots['E1'])
winners=np.stack([boots[n][:,0] for n in tau]).argmax(0)
from scipy.stats import binomtest
out=dict(best=best,stats=stats,interval_order=['macro_f1','two_recall','accuracy'],paired_vs_LR=ci(boots[best]-boots['LR']),paired_vs_deployed=ci(boots[best]-boots['E0']),pareto_accuracy_macro_recall=pareto(['accuracy','macro_f1','two_recall']),tau_bootstrap_wins={n:int((winners==i).sum()) for i,n in enumerate(tau)},exact_recall_intervals={i:list(binomtest(i,17).proportion_ci()) for i in range(18)})
(R/'results/statistics.json').write_text(json.dumps(out,indent=2))
for n in names:print(n,*[round(score(n,k),4) for k in ['accuracy','macro_f1','two_precision','two_recall','two_f1','mae']])
print(best,stats[best]['paired_vs_CE'],out['pareto_accuracy_macro_recall'],out['tau_bootstrap_wins'])

