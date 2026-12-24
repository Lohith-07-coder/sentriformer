import sys
sys.path.insert(0,'camera_ready_revision/phase_5b/embeddings')
from core import *
from sklearn.metrics import confusion_matrix,cohen_kappa_score
TAU=[0,.25,.50,.55,.60,.65,.70,.75,.80,.85,.90,.95,1.]
SEEDS=[0,42,123]
def metrics(y,p,k=5):
    c=confusion_matrix(y,p,labels=list(range(k)))
    n=c.sum(1);hits=c.diagonal()
    pr=hits/c.sum(0).clip(1);re=hits/n.clip(1);f=2*hits/(n+c.sum(0)).clip(1)
    r=dict(accuracy=float(np.mean(y==p)),macro_f1=f.mean(),weighted_f1=np.average(f,weights=n),balanced=re[n>0].mean(),precision=pr.tolist(),recall=re.tolist(),f1=f.tolist(),support=n.tolist(),matrix=c.tolist())
    if k==5:r.update(two_precision=pr[1],two_recall=re[1],two_f1=f[1],mae=np.abs(y-p).mean(),qwk=cohen_kappa_score(y,p,weights='quadratic'),errors=np.bincount(np.abs(y-p),minlength=5).tolist())
    return r
def targets(y):return (y[:,None]>torch.arange(4,device=y.device)).float()
class Head(torch.nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm!='E6':self.ce=torch.nn.Linear(256,5)
        if arm in ['E6','E7']:
            self.rank=torch.nn.Linear(256,1,bias=False)
            self.b=torch.nn.Parameter(torch.tensor([-1.,0.,0.,0.]))
    def forward(self,x):
        logits=self.ce(x) if hasattr(self,'ce') else None
        rank=None
        if hasattr(self,'rank'):
            cuts=torch.cat([self.b[:1],self.b[:1]+F.softplus(self.b[1:]).cumsum(0)])
            rank=self.rank(x)-cuts
        return logits,rank
def objective(a,b,y,arm,w,alpha):
    ce=F.cross_entropy(a,y,weight=w) if a is not None else 0.
    if arm=='E5':
        l=F.cross_entropy(a,y,reduction='none')
        return ((1-l.neg().exp()).square()*l).mean()
    if b is None:return ce
    ordinal=F.binary_cross_entropy_with_logits(b,targets(y))
    return ordinal if a is None else alpha*ce+(1-alpha)*ordinal
def decode(a,b,alpha):
    if b is None:return a.argmax(1)
    if a is None:return (b>0).sum(1)
    cumulative=F.pad(b.sigmoid(),(1,0),value=1)
    ordinal=-F.pad(cumulative,(0,1)).diff(dim=1)
    return (alpha*a.softmax(1)+(1-alpha)*ordinal).argmax(1)
def run():
    save(R/'configurations/selection.json',dict(primary='Maximum mean validation macro F1; ties lower MAE then higher accuracy; E0 reference excluded',tau=TAU,seeds=SEEDS,epochs=15,batch=256,lr=.01,alpha=[.25,.50,.75],beta=.999))
    m,_=load()
    def fetch(s):
        path=data('csat',s)
        rows=pq.read_table(path).to_pylist()
        meta=read(P/f'csat_{s}.json')
        assert meta['meta']['dataset']==sha(path) and meta['meta']['model']==sha(C) and meta['meta']['ids']==[a['id'] for a in rows] and meta['next']==len(rows)
        return torch.from_numpy(np.load(P/f'csat_{s}.npy')).cuda(),torch.tensor([r['csat_score']-1 for r in rows],device='cuda')
    x,y=fetch('train');z,v=fetch('val')
    ref=v.cpu().numpy()
    n=y.bincount().float();prior=n/n.sum()
    assert n.tolist()==[3997,273,470,1298,8921] and v.bincount().tolist()==[218,17,31,70,495]
    results=[];preds={'y':ref}
    def add(arm,p,seconds,peak,params,seed):
        pred=p.cpu().numpy()
        preds[arm+'_'+str(seed)]=pred
        results.append(dict(arm=arm,seed=seed,seconds=seconds,MiB=peak,parameters=params,**metrics(ref,pred)))
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    with torch.inference_mode():p=m.csat_head(z).argmax(1)
    torch.cuda.synchronize()
    add('E0',p,time.perf_counter()-t,torch.cuda.max_memory_allocated()/2**20,0,None)
    del m
    for seed in SEEDS:
        for name in ['E1','E3','E4','E5','E6','E7_0.25','E7_0.50','E7_0.75']:
            arm=name[:2];alpha=float(name[3:]) if arm=='E7' else 1.
            torch.manual_seed(seed)
            head=Head(arm).cuda()
            opt=torch.optim.AdamW(head.parameters(),lr=.01)
            gen=torch.Generator(device='cuda').manual_seed(seed)
            w={'E3':n.rsqrt(),'E4':.001/(1-.999**n)}.get(arm)
            torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
            for epoch in range(15):
                for idx in torch.randperm(len(y),generator=gen,device='cuda').split(256):
                    loss=objective(*head(x[idx]),y[idx],arm,w,alpha)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            with torch.no_grad():
                a,b=head(z)
                p=decode(a,b,alpha)
            torch.cuda.synchronize()
            cost=time.perf_counter()-t;peak=torch.cuda.max_memory_allocated()/2**20
            assert all(torch.isfinite(t).all() for t in head.parameters())
            params=sum(t.numel() for t in head.parameters())
            add(name,p,cost,peak,params,seed)
            print(seed,name,round(results[-1]['macro_f1'],4))
            if arm=='E1':
                for tau in TAU:add(f'E2_{tau:.2f}',(a-tau*prior.log()).argmax(1),cost,peak,params,seed)
    np.savez(P/'preds.npz',**preds)
    save(R/'results/csat.json',results)
if __name__=='__main__':run()

