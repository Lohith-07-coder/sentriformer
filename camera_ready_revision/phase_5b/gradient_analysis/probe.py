import sys
sys.path[:0]=['camera_ready_revision/phase_5b/multitask_learning','camera_ready_revision/phase_5b']
from engine import *
from csat_experiments.run import metrics
ds=datasets(True)
torch.manual_seed(486)
m,t=load()
rows=pq.read_table(data('routing','val')).to_pylist()
info=read(P/'routing_val.json')
assert info['meta']['ids']==[r['id'] for r in rows] and info['meta']['model']==sha(C)
with torch.inference_mode():
    v=torch.from_numpy(np.load(P/'routing_val.npy')).cuda()
    pred=m.category_head(v).argmax(1).cpu().numpy()
save(R/'results/routing_E0.json',metrics(np.array([r['label'] for r in rows]),pred,33))
torch.cuda.synchronize();start=time.perf_counter()
enc=m.sentriformer.encoder
names=[n for n,p in enc.named_parameters()]
layers={'shared':list(range(len(names))),'embedding':[i for i,n in enumerate(names) if n.startswith('embed_tokens')]}
for i in range(4):layers[str(i+1)]=[j for j,n in enumerate(names) if n.startswith(f'layers.{i}.')]
assert all(layers.values())
report=[]
for i in range(24):
    grads={};losses={}
    for task in ds:
        l=loss(m,t,task,ds,486+i)
        grads[task]=torch.autograd.grad(l,shared(m))
        losses[task]=l.item()
    record={'loss':losses}
    for layer,indices in layers.items():
        g={task:torch.cat([v[j].flatten() for j in indices]) for task,v in grads.items()}
        record[layer]=dict(norm={k:float(v.norm()) for k,v in g.items()},cos={a+'-'+b:float(F.cosine_similarity(g[a],g[b],dim=0)) for a,b in combinations(ds,2)})
    report.append(record)
torch.cuda.synchronize()
summary={}
for layer in layers:
    summary[layer]={}
    for pair in report[0][layer]['cos']:
        values=[r[layer]['cos'][pair] for r in report]
        summary[layer][pair]=dict(mean=statistics.mean(values),negative=sum(v<0 for v in values),frequency=np.mean(np.array(values)<0))
print(summary['shared'])
save(R/'results/gradients.json',dict(seconds=time.perf_counter()-start,summary=summary,draws=report))

