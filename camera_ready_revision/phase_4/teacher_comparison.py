"""Local inference on frozen, fully resolved main ratings. No threshold selection."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from prepare_sentiment_annotation import D
MODELS={'distilbert/distilbert-base-uncased-finetuned-sst-2-english':('714eb0fa89d2f80546fda750413ed43d93601a13',['Negative','Positive']),
'cardiffnlp/twitter-roberta-base-sentiment-latest':('3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7',['Negative','Neutral','Positive'])}
CLASSES=['Negative','Neutral','Positive']
def scores(rows,preds,binary=False):
    labels=['Negative','Positive'] if binary else CLASSES
    selected=[(r,p) for r,p in zip(rows,preds,strict=True) if r['label'] in labels]
    if not selected:return {'n':0}
    def metrics(data,weighted):
        cm=np.zeros((len(labels),3))
        for r,p in data:
            cm[labels.index(r['label']),CLASSES.index(p)]+=r['weight'] if weighted else 1
        hit=np.array([cm[i,CLASSES.index(k)] for i,k in enumerate(labels)])
        count=cm.sum(1);called=cm.sum(0)[[CLASSES.index(k) for k in labels]]
        div=lambda x,y:np.divide(x,y,out=np.zeros_like(x),where=y!=0)
        pr=div(hit,called);rc=div(hit,count);f=div(2*hit,count+called)
        return dict(accuracy=hit.sum()/cm.sum(),macro_f1=f.mean(),weighted_f1=np.average(f,weights=count),
            balanced_accuracy=rc[count>0].mean(),precision=pr.tolist(),recall=rc.tolist(),f1=f.tolist(),confusion=cm.tolist())
    rng=np.random.default_rng(486)
    strata={}
    for row in selected:strata.setdefault(row[0]['stratum'],[]).append(row)
    result={'n':len(selected),'prediction_coverage':len([p for _,p in selected if p in CLASSES])/len(selected),
            'gold_rows':labels,'prediction_columns':CLASSES,'sample':metrics(selected,False),'frame_weighted':metrics(selected,True)}
    draws=[metrics([group[i] for group in strata.values() for i in rng.integers(len(group),size=len(group))],True) for _ in range(1000)]
    result['weighted_ci95']={k:np.quantile([v[k] for v in draws],[.025,.975],axis=0).tolist() for k in draws[0] if k!='confusion'}
    return result
def run(folder):
    report=json.loads((folder/'annotation_quality_report.json').read_text())
    if report['stage']!='main' or report['n']!=500 or report['status'].get('pending'):raise ValueError('Resolve all 500 main records first')
    rows=pq.read_table(folder/'sentiment_gold_evaluation.parquet').to_pylist()
    if not rows or any(r['stage']!='main' for r in rows):raise ValueError('Invalid main gold')
    mapping={r['sample_id']:r for r in json.loads((D/'private_mapping.json').read_text(encoding='utf8')) if r['stage']=='main'}
    assert len({r['sample_id'] for r in rows})==len(rows)==report['status']['included']
    assert all(r['text']==mapping[r['sample_id']]['text'] for r in rows)
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    output={'excluded':report['status'].get('excluded',0)}
    def record(name,preds):
        output[name]={'full':scores(rows,preds),'positive_negative_gold':scores(rows,preds,True)}
        (folder/'teacher_scores.json').write_text(json.dumps(output,indent=2))
    with torch.inference_mode():
        for name,(revision,labels) in MODELS.items():
            tok=AutoTokenizer.from_pretrained(name,revision=revision)
            model=AutoModelForSequenceClassification.from_pretrained(name,revision=revision).eval()
            assert [model.config.id2label[i].capitalize() for i in range(model.config.num_labels)]==labels
            preds=[]
            for i in range(0,len(rows),8):
                batch=tok([x['text'] for x in rows[i:i+8]],return_tensors='pt',padding=True,truncation=True,max_length=512)
                preds.extend(labels[j] for j in model(**batch).logits.argmax(1).tolist())
            record(name,preds)
            del model
        sys.path.insert(0,str(Path('sentriformer/wsp').resolve()))
        from inference import SentriFormerPipeline
        for run_id in ['T5a','T4d']:
            ck=Path('sentriformer/wsp_runs')/('FINAL_'+run_id)/('sentriformer_'+run_id.lower()+'.pt')
            if not ck.exists():
                output[run_id]='missing checkpoint';continue
            pipe=SentriFormerPipeline(str(ck.resolve()),device='cpu')
            predictions=[]
            for row in rows:
                ids,mask=pipe._enc(row['text'],pipe.cat_len)
                result=pipe.model(input_ids=ids,attention_mask=mask)
                predictions.append(pipe._sent_urg(result)['sentiment']['label'].capitalize())
            record(run_id,predictions)
    (folder/'teacher_scores.json').write_text(json.dumps(output,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--round',choices=['initial','final'],default='final')
    run(D/'results'/'main'/p.parse_args().round)
