"""New frozen encoder experiment. Only train and validation features."""
import sys,os,json,csv,hashlib,time,collections
from pathlib import Path
sys.path[:0]=['.','camera_ready_revision/phase_4']
from guard_training import guard,key
from sentriformer.corpus.cleaner import clean_text,normalize_for_dedup as norm
import pyarrow.parquet as pq
import pyarrow as pa
import duckdb
P=Path('private/phase5a')
R=Path(__file__).parent
inventory=json.loads(Path('camera_ready_revision/phase_4/dataset_inventory.json').read_text())
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def verified(p):
    if sha(p)!=inventory[p]['sha256']:raise ValueError('Snapshot drift '+p)
    return p
conflicts=collections.defaultdict(set)
with open('rawdata/archive (1)/Customer_support_data.csv',encoding='utf-8-sig',newline='') as f:
    for a in csv.DictReader(f):
        t=clean_text(a['Customer Remarks'])
        if t and a['CSAT Score']: conflicts[norm(t)].add(a['CSAT Score'])
db=duckdb.connect(config={'threads':2,'memory_limit':'1GB'})
seen=set()
records={}
for s in ('val','train'):
    src=verified('sentriformer/data/supervised/csat_'+s+'.parquet')
    full=verified('sentriformer/data/'+s+'.parquet')
    data=db.sql(f"""select a.id,a.text,a.csat_score,b.group_id,a.split from '{src}' a join '{full}' b on a.id=b.id and a.text=b.text order by a.id""").to_arrow_table().to_pylist()
    assert len(data)==pq.ParquetFile(src).metadata.num_rows==len({r['id'] for r in data})
    retained=[]
    for a in data:
        assert a['split']==s and a['csat_score'] in range(1,6) and a['group_id']
        k=norm(a['text'])
        tags={('text',k),('group',a['group_id']),('id',a['id'])}
        if len(conflicts[k])>1 or tags&seen:continue
        seen.update(tags)
        retained.append(a)
    records[s]=retained
    path=P/(s+'.parquet')
    pq.write_table(pa.Table.from_pylist(retained),path)
    guard([path])
    print(s,len(data),len(retained))
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score,balanced_accuracy_score,precision_recall_fscore_support,mean_absolute_error,cohen_kappa_score
from transformers import AutoTokenizer,AutoModel
torch.set_num_threads(3)
device='cuda'
rev='1110a243fdf4706b3f48f1d95db1a4f5529b4d41'
location=Path.home()/'.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots'/rev
cache=P/('features-'+sha(P/'train.parquet')[:16]+sha(P/'val.parquet')[:16]+sha(location/'model.safetensors')[:12]+'.pt')
if not cache.exists():
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(str(location),local_files_only=True)
    encoder,info=AutoModel.from_pretrained(str(location),local_files_only=True,output_loading_info=True)
    assert not info['missing_keys'] and not info['mismatched_keys'] and encoder.config.hidden_size==384
    encoder.to(device).eval()
    features={}
    with torch.inference_mode():
        for s,rows in records.items():
            parts=[]
            for i in range(0,len(rows),64):
                x=tok([r['text'] for r in rows[i:i+64]],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
                h=encoder(**x).last_hidden_state
                m=x.attention_mask.unsqueeze(-1)
                parts.append(F.normalize((h*m).sum(1)/m.sum(1)).cpu())
            features[s]=torch.cat(parts)
    del encoder
    features['seconds']=time.perf_counter()-start
    features['peak']=torch.cuda.max_memory_allocated()/1048576
    torch.save(features,cache.with_suffix('.tmp'))
    cache.with_suffix('.tmp').replace(cache)
features=torch.load(cache,weights_only=True)
x,z=[features[s].cuda() for s in ('train','val')]
y,v=[torch.tensor([a['csat_score']-1 for a in records[s]],device=device) for s in ('train','val')]
prior=y.bincount().float()/len(y)
assert x.shape==(len(y),384) and z.shape==(len(v),384) and prior.min()>0
results=[]
def measure(name,pred,seconds,peak):
    ref=v.cpu().numpy()
    p=pred.cpu().numpy()
    prec,rec,f,_=precision_recall_fscore_support(ref,p,labels=range(5),zero_division=0)
    results.append(dict(arm=name,accuracy=accuracy_score(ref,p),macro_f1=f.mean(),balanced_accuracy=balanced_accuracy_score(ref,p),two_precision=prec[1],two_recall=rec[1],two_f1=f[1],mae=mean_absolute_error(ref,p),qwk=cohen_kappa_score(ref,p,weights='quadratic'),seconds=seconds,peak_MiB=peak))
    print(name,round(f.mean(),4),round(rec[1],4))
for arm in ('CE','sqrt_weight','inverse_weight','focal','CORAL'):
    torch.manual_seed(486)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t=time.perf_counter()
    ordinal=arm=='CORAL'
    head=torch.nn.Linear(384,1 if ordinal else 5).cuda()
    thresholds=torch.nn.Parameter(torch.zeros(4,device=device))
    opt=torch.optim.AdamW([*head.parameters(),thresholds],lr=.01)
    w=prior**(-.5 if arm=='sqrt_weight' else -1) if 'weight' in arm else None
    def logits(a):
        if not ordinal:return head(a)
        cuts=torch.cat([thresholds[:1],thresholds[:1]+F.softplus(thresholds[1:]).cumsum(0)])
        return head(a)-cuts
    for epoch in range(15):
        for idx in torch.randperm(len(y),device=device).split(256):
            out=logits(x[idx])
            if ordinal:loss=F.binary_cross_entropy_with_logits(out,(y[idx,None]>torch.arange(4,device=device)).float())
            else:
                loss=F.cross_entropy(out,y[idx],weight=w,reduction='none')
                if arm=='focal':loss=loss*(1-loss.exp()).square()
                loss=loss.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    scores=logits(z).detach()
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    peak=torch.cuda.max_memory_allocated()/1048576
    measure(arm,(scores>0).sum(1) if ordinal else scores.argmax(1),elapsed,peak)
    if arm=='CE':
        for tau in (.5,1.0):
            measure('adjust_'+str(tau),(scores-tau*prior.log()).argmax(1),elapsed,peak)
summary=dict(encoder=rev,seed=486,train=y.bincount().tolist(),val=v.bincount().tolist(),feature_seconds=features['seconds'],feature_MiB=features['peak'],selected=max(results,key=lambda r:r['macro_f1'])['arm'],validation=results)
(R/'csat_results.json').write_text(json.dumps(summary,indent=2))

