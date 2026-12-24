"""Run from extracted Phase 6 root. Validation only."""
from pathlib import Path
import sys,os,hashlib,json,random,time
os.chdir(Path(__file__).resolve().parent)
sys.path[:0]=['camera_ready_revision/phase_5b/embeddings','camera_ready_revision/phase_5b/multitask_learning','camera_ready_revision/phase_4']
import torch,pyarrow.parquet as pq
from sklearn.metrics import f1_score
from guard_training import guard
out=Path('runs');out.mkdir(exist_ok=True)
plan=json.loads(Path('schedule.json').read_text())
def dump(p,d):p.write_text(json.dumps(d,indent=2))
def verify():
    guard([Path(k) for k in plan['hashes']])
    if not torch.cuda.is_available():raise RuntimeError('CUDA required')
    print(torch.cuda.get_device_name(),torch.cuda.mem_get_info())
def collect():
    dump(Path('aggregate.json'),[json.loads(p.read_text()) for p in sorted(out.glob('*.json'))])
def train_local():
    from engine import train,datasets,load,data,batch,read
    verify()
    ds=datasets()
    for seed in plan['seeds']:
        for mode in plan['modes']:
            for specialist in (ds if mode=='M4' else [None]):
                tag=mode+'-'+str(specialist)+'-'+str(seed)
                path=out/(tag+'.pt');report=out/(tag+'.json')
                if report.exists():continue
                r=train(mode,seed,plan['steps'],ds,specialist,path)
                m,t=load()
                m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model'],strict=True)
                with torch.inference_mode():
                    for task in ([specialist] if specialist else ds):
                        rows=pq.read_table(data(task,'val')).to_pylist()
                        y=[];pred=[];total=count=0
                        for i in range(0,len(rows),8):
                            part=rows[i:i+8]
                            if task=='reply':
                                inp=batch(t,[a['context'] for a in part],256)
                                labels=batch(t,[a['response'] for a in part],128)['input_ids']
                                labels=torch.nn.functional.pad(labels,(0,1))
                                labels.scatter_(1,(labels!=0).sum(1,keepdim=True),3)
                                n=int((labels!=0).sum())
                                total+=float(m(**inp,generation_labels=labels.masked_fill(labels==0,-100))['generation_loss'])*n
                                count+=n
                            else:
                                inp=batch(t,[a['text'] for a in part],128 if task=='csat' else 256)
                                key='csat_logits' if task=='csat' else 'category_logits'
                                pred.extend(m(**inp)[key].argmax(1).tolist())
                                y.extend([a['csat_score']-1 if task=='csat' else a['label'] for a in part])
                        r[task]=dict(token_nll=total/count) if task=='reply' else dict(macro_f1=f1_score(y,pred,labels=range(5 if task=='csat' else 33),average='macro',zero_division=0))
                dump(report,dict(seed=seed,**r))
                del m
def pretrained():
    from transformers import AutoModelForSequenceClassification,AutoModelForSeq2SeqLM,AutoTokenizer,AutoConfig
    verify()
    for task in ['routing','csat','reply']:
        seq=task=='reply'
        base='google-t5/t5-small' if seq else 'distilbert/distilbert-base-uncased'
        def split(s):
            p='private/phase5a/'+s+'.parquet' if task=='csat' else 'private/phase5b/'+task+'_'+s+'.parquet'
            return pq.read_table(p).to_pylist()
        tr,va=split('train'),split('val')
        lock=out/(task+'.revision')
        if not lock.exists():
            rev=AutoConfig.from_pretrained(base)._commit_hash
            if not rev:raise ValueError('No pinned model revision')
            lock.write_text(rev)
        rev=lock.read_text()
        tok=AutoTokenizer.from_pretrained(base,revision=rev)
        for seed in plan['seeds']:
            tag='hf-'+task+'-'+str(seed)
            resume=out/(tag+'.pt')
            final=out/(tag+'.json')
            if final.exists():continue
            torch.manual_seed(seed)
            k=5 if task=='csat' else 33
            m=(AutoModelForSeq2SeqLM.from_pretrained(base,revision=rev) if seq else AutoModelForSequenceClassification.from_pretrained(base,num_labels=k,revision=rev)).cuda()
            opt=torch.optim.AdamW(m.parameters(),lr=2e-5,foreach=False)
            sig=[task,seed,rev,plan,hashlib.sha256(Path(__file__).read_bytes()).hexdigest()]
            begin=0
            if resume.exists():
                state=torch.load(resume,map_location='cpu',weights_only=True)
                if state['sig']!=sig:raise ValueError('Checkpoint mismatch')
                m.load_state_dict(state['model'],strict=True);opt.load_state_dict(state['optimizer'])
                torch.cuda.set_rng_state(state['rng']);begin=state['step'];del state
            def forward(rows):
                texts=['draft reply: '+a['context'] if seq else a['text'] for a in rows]
                x=tok(texts,padding=True,truncation=True,max_length=128 if task=='csat' else 256,return_tensors='pt').to('cuda')
                if seq:
                    y=tok(text_target=[a['response'] for a in rows],padding=True,truncation=True,max_length=128,return_tensors='pt').input_ids.cuda()
                    y[y==tok.pad_token_id]=-100
                else:y=torch.tensor([a['csat_score']-1 if task=='csat' else a['label'] for a in rows],device='cuda')
                with torch.autocast('cuda',dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):return m(**x,labels=y),y
            m.train();torch.cuda.reset_peak_memory_stats();t0=time.perf_counter()
            for step in range(begin,plan['steps']):
                opt.zero_grad(set_to_none=True)
                for micro in range(2):
                    result,_=forward(random.Random(seed+2*step+micro).sample(tr,4))
                    (result.loss/2).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                if (step+1)%100==0 or step+1==plan['steps']:
                    tmp=resume.with_suffix('.tmp')
                    torch.save(dict(sig=sig,model=m.state_dict(),optimizer=opt.state_dict(),rng=torch.cuda.get_rng_state(),step=step+1),tmp)
                    tmp.replace(resume)
            torch.cuda.synchronize()
            r=dict(task=task,revision=rev,seed=seed,segment_seconds=time.perf_counter()-t0,segment_steps=plan['steps']-begin,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
            m.eval();pred=[];truth=[];total=count=0
            with torch.inference_mode():
                for i in range(0,len(va),4):
                    result,y=forward(va[i:i+4])
                    if seq:
                        n=int((y!=-100).sum());total+=n*float(result.loss);count+=n
                    else:pred.extend(result.logits.argmax(1).tolist());truth.extend(y.tolist())
            if seq:r['token_nll']=total/count
            else:r['macro_f1']=f1_score(truth,pred,labels=range(k),average='macro',zero_division=0)
            dump(final,r);del opt,m
if __name__=='__main__':
    action=sys.argv[1]
    if action=='check':
        from engine import load
        load();verify()
    elif action=='smoke':
        from engine import train,datasets
        verify();print(train('M0',0,6,datasets()))
    elif action=='sentri':train_local()
    elif action=='pretrained':pretrained()
    elif action=='collect':collect()
    else:raise SystemExit('check | smoke | sentri | pretrained | collect')

