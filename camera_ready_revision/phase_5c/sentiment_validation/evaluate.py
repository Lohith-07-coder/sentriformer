"""Frozen evaluation. No thresholds fitted on the study."""
import sys,csv,math,json,tempfile
from pathlib import Path
import numpy as np
sys.path[:0]=['camera_ready_revision/phase_4b/label_studio','camera_ready_revision/phase_5b/embeddings']
from create_projects import API,D,read,write,check,TITLES
from validate_annotations import validate
from local import SOURCE
O=D.parent/'phase5c'
L=['Negative','Neutral','Positive']
def score(y,p,w,prob=None,conf=None):
    y,p,w=map(np.asarray,(y,p,w))
    ok=p>=0
    matrix=np.bincount(4*y+np.where(ok,p,3),weights=w,minlength=12).reshape(3,4)
    tp=matrix[:,:3].diagonal()
    truth=matrix.sum(1);pred=matrix[:,:3].sum(0)
    safe=lambda n,d:n/np.maximum(d,1e-12)
    observed=safe(tp.sum(),matrix.sum());chance=safe(truth@pred,matrix.sum()**2)
    out=dict(n=len(y),coverage=safe(w[ok].sum(),w.sum()),accuracy=observed,covered_accuracy=safe(tp.sum(),w[ok].sum()),
             macro_f1=safe(2*tp,truth+pred).mean(),precision=safe(tp,pred).tolist(),recall=safe(tp,truth).tolist(),
             confusion=matrix.tolist(),kappa=(observed-chance)/(1-chance) if chance<1 else None)
    if prob is not None:
        q=np.asarray(prob);assert np.allclose(q.sum(1),1) and np.all(q>=0)
        out['brier']=np.average(((q-np.eye(3)[y])**2).sum(1),weights=w)
        conf=q.max(1)
    if conf is not None and ok.any():
        conf=np.asarray(conf);curve=[];ece=0
        for i in range(10):
            mask=ok&(np.minimum((conf*10).astype(int),9)==i)
            if mask.any():
                a=np.average(p[mask]==y[mask],weights=w[mask]);b=np.average(conf[mask],weights=w[mask])
                curve.append([i,int(mask.sum()),b,a]);ece+=abs(a-b)*w[mask].sum()/w[ok].sum()
        out.update(reliability=curve,ece=ece)
    return out
def evaluate(rows,outputs,draws=1000):
    w=np.array([r['weight'] for r in rows]);y=np.array([L.index(r['label']) for r in rows])
    strata=np.array([r['stratum'] for r in rows]);source=np.array([r['source'] for r in rows])
    rng=np.random.default_rng(486)
    groups=[np.where(strata==s)[0] for s in sorted(set(strata))]
    idx=np.concatenate([rng.choice(g,(draws,len(g))) for g in groups],axis=1)
    result={}
    for name,(p,prob,confidence) in outputs.items():
        p=np.array(p);report=score(y,p,w,prob,confidence)
        report['sources']={s:score(y[source==s],p[source==s],w[source==s]) for s in sorted(set(source.tolist()))}
        sims=[score(y[i],p[i],w[i]) for i in idx]
        report['intervals']={k:np.percentile([v[k] for v in sims],[2.5,97.5]).tolist() for k in ['accuracy','macro_f1','coverage']}
        result[name]=report
    return result
def actual():
    api=API();q=read(D.parent/'phase5a/queues.json')['reduced']
    ids=read(D.parent/'phase5a/projects.json')
    decisions=validate(api.tasks(ids['reduced']),q)
    original=read(D/'projects.json')
    main=validate(api.tasks(original['main']),read(D/'main/tasks.json'))
    frozen={r['sample_id']:r for r in decisions}
    check(len(frozen)==150 and not any(r['sample_id'] in frozen and r['status']=='completed' for r in main),'Prior exposure')
    if any(r['status']!='completed' for r in decisions):
        print('Locked. Waiting for reduced study.');return
    study=read(D/'repeat150/protocol.json')
    check(study['original']==decisions and len(study['mapping'])==100,'Repeat freeze')
    texts={r['data']['sample_id']:r['data']['text'] for r in q}
    repeat=[p for p in api.all('projects/') if p['title']==TITLES['repeat']+' 150']
    expected=[dict(data=dict(sample_id=k,text=texts[v])) for k,v in study['mapping'].items()]
    check(len(repeat)==1 and all(r['status']=='completed' for r in validate(api.tasks(repeat[0]['id']),expected)),'Repeat pending')
    with (D/'ensemble/sampling_design_150.csv').open(encoding='utf-8-sig') as f:
        design={r['sample_id']:r for r in csv.DictReader(f)}
    assert set(design)==set(frozen)
    rows=[dict(design[k],weight=float(design[k]['weight']),label=r['label'],text=texts[k]) for k,r in frozen.items() if r['label'] in L]
    folder=O/'human_metrics';folder.mkdir(exist_ok=True)
    output=predict(rows,folder)
    write(folder/'report.json',dict(usable=len(rows),excluded=150-len(rows),metrics=evaluate(rows,output)))
def predict(rows,folder):
    import torch
    from core import load,batch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    import ensemble as e
    texts=[r['text'] for r in rows]
    digest=next(m['digest'] for m in e.ai.ollama('tags')['models'] if m['name']==e.ai.Q)
    check(digest==read(D/'training/assisted/benchmark.json')['qwen_digest'],'Model drift')
    a=e.ai.cardiff(texts);b=e.infer(texts,folder);q=[e.ai.qwen(t) for t in texts]
    probs=lambda array: (np.argmax(array,1),array,None)
    out={k:probs([[r[j] for j in L] for r in data]) for k,data in [('cardiff',a),('bertweet',b)]}
    out['qwen']=([L.index(r['sentiment']) for r in q],None,[r['confidence'] for r in q])
    for name in ['full','cascade']:
        labels=[]
        for i,text in enumerate(texts):
            def decision(v):
                return e.decide(str(i),dict(text=text,source='study',roberta=a[i],qwen=v),b[i],digest)['consensus']
            x=decision(dict(sentiment=max(a[i],key=a[i].get),confidence=1.))
            if name=='full' or x not in L:x=decision(q[i])
            labels.append(L.index(x) if x in L else -1)
        out[name]=(labels,None,None)
    path=Path.home()/'.cache/huggingface/hub/models--distilbert--distilbert-base-uncased-finetuned-sst-2-english/snapshots/714eb0fa89d2f80546fda750413ed43d93601a13'
    t=AutoTokenizer.from_pretrained(str(path),local_files_only=True)
    m=AutoModelForSequenceClassification.from_pretrained(str(path),local_files_only=True).cuda().eval()
    with torch.inference_mode():
        s=torch.cat([m(**batch(t,texts[i:i+8],512)).logits.softmax(1) for i in range(0,len(texts),8)]).cpu().numpy()
        out['sst2']=probs(np.column_stack([s[:,0],np.zeros(len(s)),s[:,1]]))
        del m
        m,t=load()
        out['sentri']=probs(torch.cat([m(**batch(t,texts[i:i+8],128))['sentiment_logits'].softmax(1) for i in range(0,len(texts),8)]).cpu().numpy())
    return out
if __name__=='__main__':
    if '--fixture' in sys.argv:
        rows=[dict(label=L[i%3],stratum=str(i%2),source='fixture',weight=1+i%2) for i in range(12)]
        y=np.arange(12)%3
        r=evaluate(rows,dict(perfect=(y,np.eye(3)[y],None),abstain=([-1]*12,None,None)),20)
        assert r['perfect']['brier']==0 and r['perfect']['kappa']==1 and r['abstain']['coverage']==0
        print('Fixture passed')
    else:actual()

