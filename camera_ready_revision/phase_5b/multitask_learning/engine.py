"""Small controlled runs. No task is imputed for missing labels."""
import sys
sys.path.insert(0,'camera_ready_revision/phase_5b/embeddings')
from core import *
from itertools import combinations
WEIGHT={'routing':1.,'csat':.3,'sentiment':.3,'reply':1.}
SIZE={'routing':8,'csat':4,'sentiment':8,'reply':4}
def datasets(probe=False):
    result={}
    for task in WEIGHT:
        if task=='sentiment' and not probe:continue
        path=data(task,'train')
        guard([path])
        rows=pq.read_table(path).to_pylist()
        if task=='sentiment':
            diag=read(P/'diagnostic_only.json')
            assert diag['sha256']==sha(path)
            for r,y in zip(rows,diag['targets'],strict=True):r['label']=y
        if task=='csat':
            for r in rows:r['label']=r['csat_score']-1
        w=None
        if task!='reply':
            counts=np.bincount([r['label'] for r in rows],minlength={'csat':5,'routing':33,'sentiment':3}[task])
            weight=np.where(counts>0,1/np.sqrt(counts.clip(1)),0.)
            w=torch.tensor(weight/weight[weight>0].mean(),device='cuda',dtype=torch.float)
        result[task]=(rows,w)
    return result
def loss(m,t,task,ds,seed):
    rows,w=ds[task]
    subset=random.Random(seed+list(WEIGHT).index(task)*1000000).sample(rows,SIZE[task])
    if task=='reply':
        b=batch(t,[r['context'] for r in subset],256)
        labels=batch(t,[r['response'] for r in subset],128)['input_ids']
        labels=F.pad(labels,(0,1))
        labels.scatter_(1,(labels!=0).sum(1,keepdim=True),m.config.eos_token_id)
        return m(**b,generation_labels=labels.masked_fill(labels==0,-100))['generation_loss']
    b=batch(t,[r['text'] for r in subset],256 if task=='routing' else 128)
    logits=m(**b)[('category' if task=='routing' else task)+'_logits']
    return F.cross_entropy(logits.float(),torch.tensor([r['label'] for r in subset],device='cuda'),weight=w)
def shared(m):
    return list(m.sentriformer.encoder.parameters())
def combine(grads,params,shared_ids,mode,rng):
    ids=[i for i,p in enumerate(params) if id(p) in shared_ids]
    if mode=='M3' and 'reply' in grads:
        for i in ids:grads['reply'][i]=None
    if mode=='M2':
        raw=[torch.cat([g[i].flatten() for i in ids]) for g in grads.values()]
        for k,g in enumerate(grads.values()):
            v=raw[k].clone()
            for j in rng.sample(range(len(raw)),len(raw)):
                if j!=k:v.add_((-torch.dot(v,raw[j]).clamp(max=0)/raw[j].square().sum().clamp(min=1e-20))*raw[j])
            offset=0
            for i in ids:
                g[i]=v[offset:offset+params[i].numel()].view_as(params[i])
                offset+=params[i].numel()
    for i,p in enumerate(params):
        for g in grads.values():
            if g[i] is not None:
                if p.grad is None:p.grad=g[i].clone()
                else:p.grad.add_(g[i])
def train(mode,seed,steps,ds,specialist=None,resume=None,accum=2):
    torch.manual_seed(seed)
    model,t=load()
    model.train()
    tasks=[specialist] if specialist else list(ds)
    scales=torch.nn.ParameterDict({k:torch.nn.Parameter(torch.zeros((),device='cuda')) for k in tasks}) if mode=='M1' else torch.nn.ParameterDict()
    params=list(model.parameters())+list(scales.parameters())
    ids={id(p) for p in shared(model)}
    heads=[p for n,p in model.named_parameters() if n.startswith(('category_head','sentiment_head','csat_head'))]+list(scales.parameters())
    body=[p for p in params if not any(p is q for q in heads)]
    opt=torch.optim.AdamW([dict(params=body,lr=3e-5),dict(params=heads,lr=3e-4)],betas=(.9,.98),foreach=False)
    start=0
    sig=[mode,seed,steps,tasks,accum,sha(C),sha(Path(__file__)),[sha(data(k,'train')) for k in tasks]]
    if resume and resume.exists():
        state=torch.load(resume,map_location='cpu',weights_only=True)
        if state['signature']!=sig:raise ValueError('Incompatible resume')
        model.load_state_dict(state['model'],strict=True);scales.load_state_dict(state['scales'])
        opt.load_state_dict(state['opt']);start=state['step'];torch.cuda.set_rng_state(state['rng'])
        del state
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    starttime=time.perf_counter();count=0
    for step in range(start,steps):
        opt.zero_grad(set_to_none=True)
        active=[k for k in tasks if k!='csat' or specialist or step%3==0]
        for micro in range(accum):
            index=seed+step*accum+micro
            grads={}
            for task in active:
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                    l=loss(model,t,task,ds,index)
                if mode=='M1':l=(-scales[task]).exp()*l+scales[task]
                elif mode!='M4':l=WEIGHT[task]*l
                grads[task]=list(torch.autograd.grad(l/accum,params,allow_unused=True))
                count+=SIZE[task]
            combine(grads,params,ids,mode,random.Random(index))
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        if resume and ((step+1)%100==0 or step+1==steps):
            tmp=resume.with_suffix('.tmp')
            torch.save(dict(signature=sig,model=model.state_dict(),opt=opt.state_dict(),step=step+1,scales=scales.state_dict(),rng=torch.cuda.get_rng_state()),tmp)
            tmp.replace(resume)
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-starttime
    return dict(mode=mode,specialist=specialist,steps=steps-start,examples=count,seconds=elapsed,peak_MiB=torch.cuda.max_memory_allocated()/2**20,examples_s=count/elapsed)
if __name__=='__main__':
    ds=datasets()
    runs=[]
    for mode in ['M0','M1','M2','M3','M4']:
        for task in (list(ds) if mode=='M4' else [None]):
            r=train(mode,0,6,ds,task)
            print(r);runs.append(r)
            save(R/'results/smoke.json',runs)

