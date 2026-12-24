"""Standalone validation-only baselines on the approved CSAT cohort."""
from pathlib import Path
import os,sys,hashlib,json,time,random
os.chdir(Path(__file__).resolve().parent)
import torch,pyarrow.parquet as pq
from sklearn.metrics import f1_score
from transformers import AutoTokenizer,AutoModel,AutoConfig,T5EncoderModel
P=Path('runs')
P.mkdir(exist_ok=True)
config=json.loads(Path('plan.json').read_text())
def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verify():
    rows={}
    for s in ['train','val']:
        p=Path('data')/(s+'.parquet')
        if sha(p)!=config['hashes'][s]:raise ValueError('Wrong snapshot: '+s)
        rows[s]=pq.read_table(p).to_pylist()
        if not all(r['split']==s and r['csat_score'] in range(1,6) for r in rows[s]):raise ValueError('Split mismatch')
        # Exact file allowlist binds every record to the source-side 600-holdout guard.
        digest=hashlib.sha256(json.dumps(sorted((r['id'],r['group_id']) for r in rows[s])).encode()).hexdigest()
        if digest!=config['cleared'][s]:raise ValueError('Holdout clearance mismatch')
    for field in ['id','group_id','text']:
        if {r[field] for r in rows['train']}&{r[field] for r in rows['val']}:raise ValueError('Overlap')
    return rows
def save(obj,path):
    tmp=path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)
def run(name,seed,smoke=False):
    cfg=config['arms'][name]
    model_id=cfg['model']
    tag=name+'-'+str(seed)
    folder=P/tag
    folder.mkdir(exist_ok=True)
    meta=folder/'revision.json'
    if meta.exists():rev=json.loads(meta.read_text())['revision']
    else:
        rev=AutoConfig.from_pretrained(model_id)._commit_hash
        if not rev:raise ValueError('Missing revision')
        meta.write_text(json.dumps(dict(revision=rev)))
    signature=[config,rev,seed,name,sha('run.py')]
    random.seed(seed);torch.manual_seed(seed)
    tok=AutoTokenizer.from_pretrained(model_id,revision=rev)
    cls=T5EncoderModel if name=='t5' else AutoModel
    encoder,info=cls.from_pretrained(model_id,revision=rev,output_loading_info=True)
    if info['missing_keys'] or info['mismatched_keys']:raise ValueError('Backbone mismatch')
    model=torch.nn.ModuleDict(dict(encoder=encoder,head=torch.nn.Linear(encoder.config.hidden_size,5),aux=torch.nn.Linear(encoder.config.hidden_size,1))).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,foreach=False)
    scaler=torch.amp.GradScaler('cuda')
    last=folder/'resume.pt'
    epoch=offset=0
    if last.exists() and not smoke:
        state=torch.load(last,weights_only=True,map_location='cpu')
        if state['signature']!=signature:raise ValueError('Incompatible resume')
        model.load_state_dict(state['model'],strict=True)
        opt.load_state_dict(state['opt']);scaler.load_state_dict(state['amp'])
        epoch,offset=state['epoch'],state['offset']
        torch.cuda.set_rng_state(state['rng'])
        del state
    def forward(batch):
        x=tok([r['text'] for r in batch],padding=True,truncation=True,max_length=128,return_tensors='pt').to('cuda')
        y=torch.tensor([r['csat_score']-1 for r in batch],device='cuda')
        with torch.autocast('cuda',dtype=torch.float16):
            m=x.attention_mask.unsqueeze(-1)
            h=(model['encoder'](**x).last_hidden_state*m).sum(1)/m.sum(1)
            logits=model['head'](h)
            loss=torch.nn.functional.cross_entropy(logits,y)
            if cfg['aux']:
                loss=loss+cfg['aux']*torch.nn.functional.mse_loss(model['aux'](h).flatten(),y.float()/4)
        return logits,loss
    t=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for e in range(epoch,3):
        model.train()
        data=list(rows['train'])
        random.Random(seed+e).shuffle(data)
        for i in range(offset,len(data),4):
            opt.zero_grad(set_to_none=True)
            _,loss=forward(data[i:i+4])
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            scaler.scale(loss).backward();scaler.step(opt);scaler.update()
            if smoke and i==76:
                torch.cuda.synchronize()
                speed=dict(examples_per_s=80/(time.perf_counter()-t),peak_MiB=torch.cuda.max_memory_allocated()/2**20)
                print(speed);(P/'throughput.json').write_text(json.dumps(speed));return
            if (i+4)%1000==0:
                save(dict(signature=signature,model=model.state_dict(),opt=opt.state_dict(),amp=scaler.state_dict(),epoch=e,offset=i+4,rng=torch.cuda.get_rng_state()),last)
        model.eval()
        pred=[]
        with torch.inference_mode():
            for j in range(0,len(rows['val']),8):
                pred.extend(forward(rows['val'][j:j+8])[0].argmax(1).tolist())
        score=f1_score([r['csat_score']-1 for r in rows['val']],pred,average='macro')
        print(tag,e,score)
        (folder/f'epoch{e}.json').write_text(json.dumps(dict(arm=name,seed=seed,epoch=e,macro_f1=score,revision=rev)))
        save(dict(signature=signature,model=model.state_dict(),opt=opt.state_dict(),amp=scaler.state_dict(),epoch=e+1,offset=0,rng=torch.cuda.get_rng_state()),last)
        offset=0
if __name__=='__main__':
    command=sys.argv[1]
    if command=='collect':
        report=[json.loads(f.read_text()) for f in sorted(P.glob('*/epoch*.json'))]
        Path('results.json').write_text(json.dumps(report,indent=2));print(len(report),'epoch reports');sys.exit()
    rows=verify()
    if not torch.cuda.is_available():raise SystemExit('CUDA required')
    print(torch.cuda.get_device_name(),torch.cuda.get_device_properties(0).total_memory/2**30,'GiB')
    if command=='benchmark':run('distilbert',0,True)
    elif command=='train':
        for arm in config['arms']:
            for seed in config['seeds']:run(arm,seed)
    elif command!='verify':raise SystemExit('verify | benchmark | train | collect')

