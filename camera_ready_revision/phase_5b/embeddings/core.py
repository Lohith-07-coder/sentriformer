import os,sys,json,hashlib,time,math,random,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[1]
ROOT=R.parents[1]
os.chdir(ROOT)
sys.path[:0]=[str(ROOT),str(R),str(R.parent/'phase_4')]
os.environ.update(HF_HUB_OFFLINE='1',MPLCONFIGDIR=str(ROOT/'private/phase5b/mpl'))
import torch,numpy as np,pyarrow.parquet as pq
import torch.nn.functional as F
from sentriformer.model.multi_task_heads import SentriFormerForMultiTask,pool_encoder_states
from sentriformer.model.config import SentriFormerConfig
from transformers import AutoTokenizer
from guard_training import guard
torch.set_num_threads(3)
P=Path('private/phase5b')
S=Path('sentriformer')
C=S/'wsp_runs/FINAL_T5a/sentriformer_t5a.pt'
T=S/'tokenizer/sentritokenizer_v1'
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')
    tmp.replace(p)
def load():
    import transformers
    assert sha(C)=='4205c569b1d175ed3378a4867c5406954ffe5f408edf696b7d0aad9016ea38f5'
    cfg=SentriFormerConfig.from_pretrained(str(S/'checkpoints/config.json'))
    cfg.num_categories=read(S/'data/supervised/classification_labels.json')['num_classes']
    model=SentriFormerForMultiTask(cfg)
    raw=torch.load(C,map_location='cpu',weights_only=True)
    state=raw.get('model_state_dict',raw)
    model.load_state_dict(state,strict=True)
    tok=AutoTokenizer.from_pretrained(str(T),local_files_only=True)
    net=model.sentriformer
    n=sum(p.numel() for p in model.parameters())
    assert n==11654698 and len(tok)==cfg.vocab_size and tok.pad_token_id==0
    assert net.encoder.embed_tokens.weight is net.decoder.embed_tokens.weight is model.lm_head.weight is net.shared_embeddings.weight
    assert all(torch.equal(v,state[k]) and torch.isfinite(v).all() for k,v in model.state_dict().items())
    save(R/'results/architecture.json',dict(config=cfg.to_dict(),parameters=n,sha256=sha(C),tokenizer=sha(T/'tokenizer.json'),transformers=transformers.__version__,torch=torch.__version__,tied=True,strict=True))
    return model.eval().cuda(),tok
def data(task,s):
    return Path('private/phase5a')/(s+'.parquet') if task=='csat' else P/(task+'_'+s+'.parquet')
def batch(tok,txt,L):
    return {k:v.cuda() for k,v in tok(txt,truncation=True,max_length=L,padding=True,return_tensors='pt').items() if k in ['input_ids','attention_mask']}
@torch.inference_mode()
def extract(m,t,task,s):
    src=data(task,s)
    guard([src])
    rows=pq.read_table(src).to_pylist()
    assert all(r['split']==s for r in rows)
    if task=='csat':
        assert sha(src)==read(R.parent/'phase_5a/rtx4050/plan.json')['hashes'][s]
        assert (len(rows),sum(r['csat_score']==2 for r in rows))==((14959,273) if s=='train' else (831,17))
    L=256 if task=='routing' else 128
    name=task+'_'+s
    f=P/(name+'.npy');j=P/(name+'.json')
    meta=dict(model=sha(C),dataset=sha(src),tokenizer=sha(T/'tokenizer.json'),pool='attention-mask mean',width=256,length=L,split=s,ids=[r['id'] for r in rows],dtype='float32',precision='fp32')
    if j.exists():
        info=read(j)
        assert info['meta']==meta and f.exists()
    else:info=dict(meta=meta,next=0,seconds=0,peak=0)
    x=np.lib.format.open_memmap(f,mode='r+' if j.exists() else 'w+',dtype=np.float32,shape=(len(rows),256))
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]['text']))
    torch.cuda.reset_peak_memory_stats()
    while info['next']<len(order):
        start=time.perf_counter()
        end=min(len(order),info['next']+2048)
        while info['next']<end:
            i=info['next']
            size=128 if len(rows[order[i]]['text'])<240 else 48
            idx=order[i:min(end,i+size)]
            b=batch(t,[rows[k]['text'] for k in idx],L)
            h=pool_encoder_states(m.sentriformer.encoder(**b),b['attention_mask'])
            assert torch.isfinite(h).all()
            x[idx]=h.cpu().numpy()
            info['next']+=len(idx)
        x.flush()
        info['seconds']+=time.perf_counter()-start
        info['peak']=max(info['peak'],torch.cuda.max_memory_allocated()/2**20)
        save(j,info);print(name,end)
    idx=order[::max(1,len(order)//32)][:32]
    direct=m(**batch(t,[rows[k]['text'] for k in idx],L))['pooled_features'].cpu().numpy()
    diff=float(np.max(np.abs(direct-x[idx])))
    assert diff<.001,diff
    start=time.perf_counter()
    a=torch.from_numpy(np.load(f)).cuda()
    torch.cuda.synchronize()
    reload=time.perf_counter()-start
    save(R/'results'/(name+'_cache.json'),dict(rows=len(x),seconds=info['seconds'],rows_s=len(x)/info['seconds'],peak_MiB=info['peak'],bytes=f.stat().st_size,reload_seconds=reload,max_abs=diff,checked=len(idx),dataset=meta['dataset'],length=L))
if __name__=='__main__':
    model,tok=load()
    for task in sys.argv[1:] or ['csat']:
        for s in ['train','val']:extract(model,tok,task,s)


