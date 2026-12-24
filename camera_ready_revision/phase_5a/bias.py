import csv,statistics,sys,json
from collections import Counter
from pathlib import Path
from queues import csvrows,SOURCE,read,write,E,D
from ensemble import MODELS,LABELS,decide,OUT
report={}
orig=read(OUT/'benchmark.json')
third=read(E/'bertweet.json')['rows']
rows=[decide(f'TRAIN{i:03}',r,b,orig['qwen_digest']) for i,(r,b) in enumerate(zip(orig['rows'],third))]
assert len(rows)==100
stored={r['sample_id']:r for r in csvrows('automated_annotations')}
assert all(all(str(r[k])==stored[r['sample_id']][k] for k in MODELS+['consensus']) for r in rows)
for model in MODELS:
    other=[k for k in MODELS if k!=model]
    report[model]={'dissent':sum(r[other[0]]==r[other[1]]!=r[model] for r in rows)}
    for label in LABELS:
        g=[r for r in rows if r[model]==label]
        x=[r[model+'_score'] for r in g]
        n=len(x)
        kept=sum(r['silver'] for r in g)
        report[model][label]=dict(n=n,silver=kept,acceptance_rate=kept/n,rejection_rate=1-kept/n,
          confidence=[sum(v<.7 for v in x),sum(.7<=v<.9 for v in x),sum(v>=.9 for v in x)],
          mean=statistics.mean(x),disagreement=sum(r['votes']<3 for r in g),
          ambiguous=sum(r['consensus']=='Ambiguous' for r in g),abstain=sum(r['consensus']=='Abstain' for r in g),
          flags=Counter(s for r in g for s in r['flags'].split(', ') if s))
    print(model,report[model]['dissent'],report[model]['Neutral'])
g=[r for r in rows if r['votes']==3 and r['vote']=='Neutral']
report['neutral_unanimous']=dict(n=len(g),flags=Counter(s for r in g for s in r['flags'].split(', ') if s))
print(report['neutral_unanimous'])
write(Path(__file__).with_name('bias_results.json'),report)

def calibrate():
    # Fit P(correct | predicted class, score) on completed development judgments only.
    from sklearn.linear_model import LogisticRegression
    from ai_preannotation import cardiff,qwen
    from ensemble import infer
    path=SOURCE/'development_only.csv'
    with path.open(encoding='utf-8-sig') as f:dev=list(csv.DictReader(f))
    frozen={r['sample_id']:r['text'] for r in read(SOURCE/'private_mapping.json') if r['stage']=='development'}
    assert len(dev)==len(frozen)==50 and {r['sample_id']:r['redacted_text'] for r in dev}==frozen
    if not all(r['human_label'] in LABELS+['Ambiguous','Unusable'] for r in dev):
        print('Calibration locked, valid development decisions',sum(r['human_label'] in LABELS for r in dev));return
    folder=D/'development_calibration'
    folder.mkdir(exist_ok=True)
    texts=[r['redacted_text'] for r in dev]
    output={}
    for model,values in [('cardiff',cardiff(texts)),('bertweet',infer(texts,folder)),('qwen',[qwen(t) for t in texts])]:
        for label in LABELS:
            data=[]
            for r,v in zip(dev,values):
                top,score=(v['sentiment'],v['confidence']) if model=='qwen' else (max(v,key=v.get),max(v.values()))
                if top==label and r['human_label'] in LABELS:data.append((score,int(label==r['human_label'])))
            k=model+'_'+label
            output[k]=dict(n=len(data),status='insufficient')
            if len(data)>=10 and min(Counter(y for _,y in data).get(v,0) for v in [0,1])>=3:
                fit=LogisticRegression().fit([[x] for x,y in data],[y for x,y in data])
                output[k].update(status='exploratory',slope=fit.coef_[0,0],intercept=fit.intercept_[0])
    write(folder/'parameters.json',output)
calibrate()

