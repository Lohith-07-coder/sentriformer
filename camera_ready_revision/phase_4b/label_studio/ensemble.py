"""Offline silver labels, blind sampling and gated evaluation."""
import csv, math, random, re, hashlib, json, statistics
from collections import Counter, defaultdict
import ai_preannotation as ai
from local import D, HERE, SOURCE, read, write
from create_projects import API, TITLES, check
from validate_annotations import validate
from publish_training import OUT, prepare
import pyarrow as pa
import pyarrow.parquet as pq

DEST = D/'ensemble'
DEST.mkdir(exist_ok=True)
MODEL = D/'models/bertweet'
REV = '924fc4c80bccb8003d21fe84dd92c7887717f245'
NAME = 'SentriFormer - Automated Sentiment Benchmark'
BERT = 'finiteautomata/bertweet-base-sentiment-analysis@'+REV
RULE = 'SentriFormer-silver-v1'
LABELS = ai.LABELS
MODELS = ['cardiff','qwen','bertweet']


def infer(texts, folder):
    check((MODEL/'revision').read_text().strip()==REV,'BERTweet revision mismatch')
    path=folder/'bertweet.json'
    stamp=hashlib.sha256(json.dumps([REV,texts]).encode()).hexdigest()
    cache=read(path) if path.exists() else dict(stamp=stamp,rows=[])
    check(cache['stamp']==stamp,'Different BERTweet input')
    if len(cache['rows'])<len(texts):
        import torch
        from transformers import BertweetTokenizer, AutoModelForSequenceClassification
        device='cuda' if torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>1500*1024**2 else 'cpu'
        tok=BertweetTokenizer.from_pretrained(str(MODEL),local_files_only=True,normalization=False)
        model=AutoModelForSequenceClassification.from_pretrained(str(MODEL),local_files_only=True).eval().to(device)
        check(model.config.id2label=={0:'NEG',1:'NEU',2:'POS'},'Wrong label order')
        with torch.inference_mode():
            for i in range(len(cache['rows']),len(texts),8):
                batch=tok(texts[i:i+8],padding=True,truncation=True,max_length=128,return_tensors='pt').to(device)
                for probs in model(**batch).logits.softmax(-1).cpu().tolist():
                    cache['rows'].append(dict(zip(LABELS,probs)))
                write(path,cache)
                print('BERTweet',device,len(cache['rows']))
    return cache['rows']


def audit(api):
    ids=read(D/'projects.json')
    counts={}
    for stage in ['pilot','main']:
        tasks=api.tasks(ids[stage])
        decisions=validate(tasks,read(D/stage/'tasks.json'))
        counts[stage]=sum(r['status']=='completed' for r in decisions)
    matches=[p for p in api.all('projects/') if p['title']==NAME]
    check(len(matches)<=1,'Conflicting benchmarks')
    project=matches[0] if matches else api.call('projects/','POST',json=dict(
        title=NAME,label_config=(HERE/'sentiment_interface.xml').read_text(encoding='utf8'),
        description='Locked until completion of independent evaluation. Evaluation only. No training or tuning.',
        show_collab_predictions=False))
    pid=project['id']
    check(pid not in ids.values() and not project.get('show_collab_predictions'),'Unsafe destination')
    if counts['main']<500:
        check(not api.tasks(pid),'Benchmark must remain empty while blind')
    print('Validated',counts,'benchmark',pid)
    return counts,pid


def training():
    if not (OUT/'review_queue.json').exists() or not (OUT/'benchmark.json').exists():
        OUT.mkdir(exist_ok=True)
        ai.T=OUT
        ai.run()
    expected=prepare()
    state=read(OUT/'benchmark.json')
    rows=state['rows']
    stamp=hashlib.sha256(json.dumps([{k:r[k] for k in ['id','group_id','text','split','source']} for r in rows],sort_keys=True).encode()).hexdigest()
    check(stamp==state['sample_hash'] and state['cardiff_revision']==ai.REV,'Changed benchmark')
    check(state['qwen_digest']==next(m['digest'] for m in ai.ollama('tags')['models'] if m['name']==ai.Q),'Qwen revision changed')
    excluded=read(SOURCE/'excluded_from_training.json')
    for field in ['id','group_id']:
        check(not {r[field] for r in rows}.intersection(x[field] for x in excluded),'Holdout overlap')
    check(len(excluded)==600 and not {ai.key(r['text']).hex() for r in rows}.intersection(x['key'] for x in excluded),'Holdout text')
    return rows,expected,state['qwen_digest']




def decide(sid,row,b,digest):
    p,q=row['roberta'],row['qwen']
    for v in [p,b]:
        check(set(v)==set(LABELS) and all(0<=x<=1 for x in v.values()) and abs(sum(v.values())-1)<1e-5,'Invalid probabilities')
    check(q['sentiment'] in LABELS and 0<=q['confidence']<=1,'Invalid Qwen prediction')
    votes=[max(p,key=p.get),q['sentiment'],max(b,key=b.get)]
    scores=[max(p.values()),q['confidence'],max(b.values())]
    counts=Counter(votes)
    top,n=counts.most_common(1)[0]
    entropy=-sum(x/3*math.log(x/3,3) for x in counts.values())
    def uncertainty(dist):
        return -sum(x*math.log(x,3) for x in dist.values() if x)
    h=max(uncertainty(p),uncertainty(b))
    t=row['text'].lower()
    mixed=bool(re.search(r'\b(but|however|although|yet|except|despite)\b',t))
    sarcasm=bool(re.search(r'\b(yeah right|thanks for nothing|great job|well done|just perfect|as if)\b|/s\b|🙄',t))
    flags={'split vote':n<3,'weak score':min(scores)<.70,'high entropy':h>.75,
           'mixed cue':mixed,'sarcasm cue':sarcasm}
    outcome=('Abstain' if n==1 or min(scores)<.5 else
             'Ambiguous' if any(flags.values()) else top)
    result=dict(sample_id=sid,source=row['source'],origin='AI only',rule=RULE,
                cardiff_revision=ai.REV,qwen_digest=digest,bertweet_revision=REV,
                vote=top if n>=2 else 'Abstain',votes=n,consensus=outcome,
                silver=outcome in LABELS,accepted_for_training=False,
                confidence=min(scores),vote_entropy=entropy,max_entropy=h,
                priority=round(3*entropy+2*(1-min(scores))+h+mixed+sarcasm,5),
                flags=', '.join(k for k,v in flags.items() if v))
    for k,v,s in zip(MODELS,votes,scores):
        result[k]=v
        result[k+'_score']=s
    for name,dist in [('cardiff',p),('bertweet',b)]:
        for label,score in dist.items():
            result[name+'_'+label.lower()]=score
    return result


def prediction(version,label,score):
    result=[] if label=='Abstain' else [dict(from_name='sentiment',to_name='complaint',type='choices',value={'choices':[label]})]
    return dict(model_version=version,score=score,result=result)


def extras(r):
    return [prediction(BERT,r['bertweet'],r['bertweet_score']),
            prediction(RULE+('-Abstain' if r['consensus']=='Abstain' else ''),r['consensus'],r['confidence'])]


def sync(api,pid,expected,results):
    def reconcile():
        tasks=api.tasks(pid)
        check(len(tasks)==len(expected)==len(results),'Unexpected project size')
        seen=set()
        missing=[]
        for t in tasks:
            sid=t['data']['sample_id']
            check(sid in expected and sid not in seen and expected[sid][0]['data']==t['data'],'Unexpected task')
            seen.add(sid)
            wanted=expected[sid][0]['predictions']+extras(results[sid])
            for i,w in enumerate(wanted):
                matches=[p for p in t['predictions'] if p['model_version']==w['model_version']]
                if not matches:
                    # Restore missing model outputs from the validated local cache.
                    missing.append(dict(task=t['id'],**w))
                else:
                    check(len(matches)==1 and matches[0]['result']==w['result'] and abs(matches[0]['score']-w['score'])<1e-6,'Prediction drift')
        return missing
    pending=reconcile()
    print('Missing predictions',len(pending))
    for i in range(0,len(pending),20):
        api.call(f'projects/{pid}/import/predictions','POST',json=pending[i:i+20])
        print('Uploaded',min(i+20,len(pending)))
    check(not reconcile(),'Incomplete prediction import')


def table(name,rows,fields=None):
    with (DEST/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run_training(api,rows,expected,digest,probs):
    pid=read(D/'projects.json')['training']
    check(api.call(f'projects/{pid}/')['title']==TITLES['training'],'Unexpected project')
    results=[decide(f'TRAIN{i:03}',r,b,digest) for i,(r,b) in enumerate(zip(rows,probs))]
    check(len(results)==100,'Incomplete')
    sizes=Counter(r['vote'] for r in results)
    for r in results:
        if r['vote'] in LABELS and sizes[r['vote']]<len(results)/3:
            r['priority']+=.5
            r['flags']=(r['flags']+', minority vote').strip(', ')
    results.sort(key=lambda r:-r['priority'])
    table('automated_annotations',results)
    pq.write_table(pa.Table.from_pylist(results),DEST/'automated_annotations.parquet')
    check(pq.read_table(DEST/'automated_annotations.parquet').to_pylist()==results,'Parquet mismatch')
    sync(api,pid,expected,{r['sample_id']:r for r in results})
    by_id={r['sample_id']:r for r in results}
    silver=[dict(**r,text=expected[sid][0]['data']['text']) for sid,r in by_id.items() if r['silver']]
    pq.write_table(pa.Table.from_pylist(silver),DEST/'silver_candidates.parquet')
    return results



def proposal(n):
    groups=defaultdict(list)
    for r in read(SOURCE/'private_mapping.json'):
        if r['stage']=='main':
            groups[r['stratum']].append(r)
    check(sum(map(len,groups.values()))==500,'Main frame changed')
    take={s:min(2,len(g)) for s,g in groups.items()}
    while sum(take.values())<n:
        s=max(sorted(groups),key=lambda s:n*len(groups[s])/500-take[s])
        take[s]+=1
    rng=random.Random(486)
    sample=[]
    for s in sorted(groups):
        g=groups[s]
        for r in rng.sample(sorted(g,key=lambda r:r['sample_id']),take[s]):
            sample.append(dict(sample_id=r['sample_id'],source=r['source'],stratum=s,
                               weight=r['weight']*len(g)/take[s]))
    rng.shuffle(sample)
    table('sampling_design_'+str(n),sample)
    w=[r['weight'] for r in sample]
    eff=sum(w)**2/sum(x*x for x in w)
    if n==150:
        selected={r['sample_id'] for r in sample}
        blind=[r for r in read(D/'main/tasks.json') if r['data']['sample_id'] in selected]
        check(len(blind)==150,'Missing sample')
        rng.shuffle(blind)
        write(DEST/'A_blind_proposal.json',blind)
    return dict(n=n,sources=Counter(r['source'] for r in sample),effective_n=round(eff,1),
                approximate_half_width_pp=round(98/math.sqrt(eff),2))


def reports(results,counts,pid):
    certain=[r for r in results if r['silver']]
    difficult=[r for r in results if not r['silver']]
    qa=random.Random(486).sample(sorted(certain,key=lambda r:r['sample_id']),min(10,len(certain)))
    for name,rows in [('model_disagreement_analysis',[r for r in results if r['votes']<3]),
                      ('high_confidence_predictions',certain),('uncertain_predictions',difficult),
                      ('B_difficult',difficult),('C_random_audit',qa),('human_review_required',difficult+qa)]:
        table(name,rows,list(results[0]))
    hist=Counter(r['votes'] for r in results)
    agreement=dict(unanimous=hist[3],exactly_two=hist[2],majority_including_unanimous=hist[2]+hist[3],
                   no_majority=hist[1],n=len(results),
                   pairwise={a+'_'+b:sum(r[a]==r[b] for r in results) for i,a in enumerate(MODELS) for b in MODELS[i+1:]})
    write(DEST/'model_agreement_report.json',agreement)
    dist={m:Counter(r[m] for r in results) for m in MODELS+['consensus']}
    workload={'Pilot':50-counts['pilot'],'Main':500-counts['main'],'Repeat planned':100,
              'Uncertain queue':len(difficult),'Random QA':len(qa)}
    stats=dict(benchmark_project=pid,agreement=agreement,distribution=dist,silver=len(certain),
               uncertain=len(difficult),workload=workload,proposals=[proposal(n) for n in [100,125,150]],
               means={m:statistics.mean(r[m+'_score'] for r in results) for m in MODELS})
    write(DEST/'annotation_statistics.json',stats)
    (DEST/'reduced_validation_protocol.md').write_bytes((HERE/'reduced_validation_protocol.md').read_bytes())
    print(stats)
    import os
    os.environ['MPLCONFIGDIR']=str(DEST/'mplcache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    def chart(name,title,labels,series):
        fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
        for i,(legend,values) in enumerate(series.items()):
            width=.78/len(series)
            bars=ax.bar([j+width*(i-(len(series)-1)/2) for j in range(len(labels))],values,width,
                        label=legend,color=['#006965','#4769aa','#c16627'][i])
            ax.bar_label(bars,padding=2)
        ax.set_xticks(range(len(labels)),labels)
        ax.set_title(title,loc='left',pad=16)
        ax.set_ylabel('Records')
        ax.margins(y=.22)
        if len(series)>1:
            ax.legend(loc='upper center',ncol=3,frameon=False)
        fig.savefig(DEST/(name+'.png'),dpi=160)
        plt.close(fig)
    chart('agreement','Training votes',['Unanimous','Two agree','All differ'],{'n':[hist[i] for i in [3,2,1]]})
    chart('model_predictions','Individual model predictions',LABELS,{m:[dist[m][k] for k in LABELS] for m in MODELS})
    labels=LABELS+['Ambiguous','Abstain']
    chart('sentiment','Silver candidates and unresolved records',labels,{'n':[dist['consensus'][k] for k in labels]})
    chart('confidence','Model scores · Qwen is self-reported',['Below 0.70','0.70 to <0.90','0.90 and above'],
          {m:[sum(lo<=r[m+'_score']<hi for r in results) for lo,hi in [(0,.7),(.7,.9),(.9,1.01)]] for m in MODELS})
    chart('workload','Blind study and proposed training review queues',list(workload),{'n':list(workload.values())})




def benchmark(api,pid,counts,digest):
    """A single local account can see every project. Never publish early."""
    protocol=D/'repeat/protocol.json'
    if counts!={'pilot':50,'main':500} or not protocol.exists():
        print('Evaluation locked pending blind study and repeat')
        return
    freeze=read(protocol)
    tasks=read(D/'main/tasks.json')
    main=validate(api.tasks(read(D/'projects.json')['main']),tasks)
    check(main==freeze['original'],'Main changed since freeze')
    text={t['data']['sample_id']:t['data']['text'] for t in tasks}
    repeat=[p for p in api.all('projects/') if p['title']==TITLES['repeat']]
    blind=[dict(data=dict(sample_id=k,text=text[v])) for k,v in freeze['mapping'].items()]
    if len(repeat)!=1 or len(blind)!=100 or any(r['status']!='completed' for r in validate(api.tasks(repeat[0]['id']),blind)):
        print('Repeat pending')
        return
    folder=DEST/'evaluation_only'
    folder.mkdir(exist_ok=True)
    path=folder/'checkpoint.json'
    stamp=hashlib.sha256(json.dumps([text,digest,REV,ai.REV],sort_keys=True).encode()).hexdigest()
    state=read(path) if path.exists() else dict(stamp=stamp,qwen={})
    check(state['stamp']==stamp,'Evaluation sources changed')
    keys=sorted(text)
    texts=[text[k] for k in keys]
    b=infer(texts,folder)
    if 'cardiff' not in state:
        state['cardiff']=ai.cardiff(texts)
        write(path,state)
    for k in keys:
        if k not in state['qwen']:
            state['qwen'][k]=ai.qwen(text[k])
            write(path,state)
    expected={}
    results={}
    for i,k in enumerate(keys):
        row=dict(text=text[k],source='evaluation only',roberta=state['cardiff'][i],qwen=state['qwen'][k])
        r=results[k]=decide(k,row,b[i],digest)
        expected[k]=[dict(data=dict(sample_id=k,text=text[k]),predictions=[
            prediction('cardiff-'+ai.REV,r['cardiff'],r['cardiff_score']),
            prediction(ai.Q+'@'+digest,r['qwen'],r['qwen_score'])])]
    write(folder/'predictions.json',results)
    existing=api.tasks(pid)
    seen={t['data']['sample_id'] for t in existing}
    check(len(seen)==len(existing) and seen<=set(keys),'Unknown evaluation tasks')
    pending=[expected[k][0] for k in keys if k not in seen]
    for i in range(0,len(pending),20):
        api.call(f'projects/{pid}/import','POST',json=pending[i:i+20])
    sync(api,pid,expected,results)


def main():
    api=API()
    counts,pid=audit(api)
    rows,expected,digest=training()
    probs=infer([r['text'] for r in rows],DEST)
    results=run_training(api,rows,expected,digest,probs)
    reports(results,counts,pid)
    benchmark(api,pid,counts,digest)


if __name__=='__main__':
    main()
