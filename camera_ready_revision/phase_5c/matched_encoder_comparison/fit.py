import sys
sys.path[:0]=['camera_ready_revision/phase_5b/embeddings','camera_ready_revision/phase_5b']
from csat_experiments.run import *
from sklearn.model_selection import StratifiedGroupKFold
from sample_frame import key
D=R.parent/'phase_5c'; O=Path('private/phase5c')
def fit(x,y,z,v,arm,seed):
    torch.manual_seed(seed)
    h=Head(arm[:2])
    if x.shape[1]!=256:
        torch.manual_seed(seed)
        if hasattr(h,'ce'):h.ce=torch.nn.Linear(x.shape[1],5)
        if hasattr(h,'rank'):h.rank=torch.nn.Linear(x.shape[1],1,bias=False)
    h.cuda()
    alpha=float(arm[3:]) if arm.startswith('E7') else 1.
    opt=torch.optim.AdamW(h.parameters(),lr=.01)
    gen=torch.Generator(device='cuda').manual_seed(seed)
    n=y.bincount().float()
    w={'E3':n.rsqrt(),'E4':.001/(1-.999**n)}.get(arm)
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.perf_counter()
    for _ in range(15):
        for ix in torch.randperm(len(y),generator=gen,device='cuda').split(256):
            l=objective(*h(x[ix]),y[ix],arm[:2],w,alpha)
            opt.zero_grad(set_to_none=True);l.backward();opt.step()
    with torch.no_grad():
        a,b=h(z)
        predictions={arm:decode(a,b,alpha)}
        if arm=='E1':
            for tau in TAU:predictions[f'E2_{tau:.2f}']=(a-tau*(n/n.sum()).log()).argmax(1)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    return {k:(dict(arm=k,seed=seed,seconds=elapsed,MiB=torch.cuda.max_memory_allocated()/2**20,**metrics(v.cpu().numpy(),p.cpu().numpy())),p.cpu().numpy()) for k,p in predictions.items()}
def cohort(s):
    path=data('csat',s)
    guard([path])
    assert sha(path)==read(R.parent/'phase_5a/rtx4050/plan.json')['hashes'][s]
    rows=pq.read_table(path).to_pylist()
    assert len({a['id'] for a in rows})==len(rows)
    assert read(P/f'csat_{s}.json')['meta']['ids']==[a['id'] for a in rows]
    return rows,torch.tensor([a['csat_score']-1 for a in rows],device='cuda')
def matched():
    rows,y=cohort('train');val,v=cohort('val')
    rev=read(R.parent/'phase_5a/csat_results.json')['encoder']
    model=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/rev/'model.safetensors'
    path=Path('private/phase5a')/('features-'+sha(data('csat','train'))[:16]+sha(data('csat','val'))[:16]+sha(model)[:12]+'.pt')
    f=torch.load(path,weights_only=True)
    x,z=f['train'].cuda(),f['val'].cuda()
    assert x.shape==(len(y),384) and z.shape==(len(v),384) and torch.isfinite(x).all()
    results=[];preds={}
    for seed in SEEDS:
        for arm in ['E1','E3','E4','E5','E6','E7_0.25','E7_0.50','E7_0.75']:
            for k,(r,p) in fit(x,y,z,v,arm,seed).items():
                results.append(r);preds[k+'_'+str(seed)]=p
        print('MiniLM seed',seed)
    save(D/'results/minilm.json',results)
    np.savez(O/'mini.npz',**preds)
def cross():
    rows,y=cohort('train')
    x=torch.from_numpy(np.load(P/'csat_train.npy')).cuda()
    groups=list(range(len(rows)))
    def root(i):
        while groups[i]!=i:i=groups[i]
        return i
    found={}
    for i,r in enumerate(rows):
        for k in (r['group_id'],key(r['text'])):
            groups[root(i)]=root(found.setdefault(k,i))
    groups=[root(i) for i in range(len(rows))]
    print('unique clusters',len(set(groups)))
    np.save(O/'clusters.npy',groups)
    folds=StratifiedGroupKFold(5,shuffle=True,random_state=486)
    save(D/'csat_cross_validation/design.json',dict(objective='Rank by mean held-out macro F1 then lower MAE. Fixed prior coefficient 0.80 from Phase 5B, no fold tuning.',seed=486,head_seeds=SEEDS))
    out=[];preds={};folds_id=np.zeros(len(y),int)
    for fold,(tr,va) in enumerate(folds.split(rows,y.cpu().numpy(),groups),1):
        assert not {groups[i] for i in tr}.intersection(groups[i] for i in va)
        folds_id[va]=fold
        for seed in SEEDS:
            for arm in ['E1','E3','E6']:
                for k,(r,p) in fit(x[tr],y[tr],x[va],y[va],arm,seed).items():
                    if k not in ['E1','E2_0.80','E3','E6']:continue
                    out.append(dict(fold=fold,**r))
                    preds.setdefault(k+'_'+str(seed),np.full(len(y),-1))[va]=p
        print('fold',fold,len(va),int((y[va]==1).sum()))
        save(O/'fold_progress.json',out)
    assert len(out)==60 and all((p>=0).all() for p in preds.values())
    np.savez(O/'cv.npz',y=y.cpu().numpy(),fold=folds_id,**preds)
    save(D/'results/cv.json',out)
if __name__=='__main__':
    if not (O/'mini.npz').exists():matched()
    cross()

