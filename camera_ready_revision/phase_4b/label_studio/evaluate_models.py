"""Locked test evaluation. No thresholds or model selection on this sample."""
from local import D,read,write,HERE,SOURCE
import os,sys,json,csv,datetime
E=D/'exports'
def run():
    if not (E/'latest.json').exists() or not read(E/'latest.json')['gold']:
        print('Evaluation locked. Complete and export all 500 main ratings first.');return
    folder=E/'history'/read(E/'latest.json')['snapshot']
    from validate_annotations import validate
    decisions=validate(read(folder/'raw.json')['main'],read(D/'main/tasks.json'))
    if len(decisions)!=500 or any(r['status']!='completed' for r in decisions):raise ValueError('Invalid completed set')
    import pyarrow.parquet as pq
    rows=pq.read_table(folder/'sentiment_human_gold.parquet').to_pylist()
    expected={r['sample_id']:r['label'] for r in decisions if r['label'] not in ('Ambiguous','Unusable')}
    frozen={r['sample_id']:r for r in read(SOURCE/'private_mapping.json') if r['stage']=='main'}
    if not rows or len(rows)!=len(expected) or {r['sample_id']:r['label'] for r in rows}!=expected:raise ValueError('Gold labels differ')
    if not all(all(r[k]==frozen[r['sample_id']][k] for k in ('text','stratum','weight','stage')) for r in rows):raise ValueError('Gold population mismatch')
    from ai_preannotation import cardiff,qwen,Q,ollama,ROOT
    from teacher_comparison import scores,MODELS,CLASSES
    from repeat_study import kappa
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    target=folder/'models';target.mkdir(exist_ok=True)
    def sst():
        name=next(iter(MODELS));revision,labels=MODELS[name]
        tok=AutoTokenizer.from_pretrained(name,revision=revision,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(name,revision=revision,local_files_only=True).eval()
        if [model.config.id2label[i].capitalize() for i in range(2)]!=labels:raise ValueError('Unexpected SST labels')
        return [labels[model(**tok(r['text'],return_tensors='pt',max_length=512,truncation=True)).logits.argmax(1).item()] for r in rows]
    def sentri(run_id):
        sys.path.insert(0,str(ROOT/'sentriformer/wsp'))
        from inference import SentriFormerPipeline
        path=ROOT/'sentriformer/wsp_runs'/('FINAL_'+run_id)/('sentriformer_'+run_id.lower()+'.pt')
        pipe=SentriFormerPipeline(str(path),device='cpu')
        out=[]
        for r in rows:
            ids,mask=pipe._enc(r['text'],pipe.cat_len)
            out.append(pipe._sent_urg(pipe.model(input_ids=ids,attention_mask=mask))['sentiment']['label'].capitalize())
        return out
    def local_llm():
        digest=next(m['digest'] for m in ollama('tags')['models'] if m['name']==Q)
        if digest!=read(D/'training/benchmark.json')['qwen_digest']:raise ValueError('Qwen version changed')
        values=[]
        for r in rows:
            try:values.append(qwen(r['text'])['sentiment'])
            except (ValueError,KeyError,RuntimeError):values.append(None)
        return values
    methods={'SST-2':sst,'Cardiff':lambda:[max(v,key=v.get) for v in cardiff([r['text'] for r in rows])],
             'Qwen':local_llm,'T5a':lambda:sentri('T5a'),'T4d':lambda:sentri('T4d')}
    result={};table=[]
    with torch.inference_mode():
        for name,method in methods.items():
            try:
                pred=method()
                report,summary=measure(rows,pred,name,scores,kappa)
                result[name]=report;table.append(summary)
            except Exception as error:
                result[name]={'unavailable':type(error).__name__}
                print(name,'unavailable',type(error).__name__)
            write(target/'metrics.json',result)
    if table:
        with (target/'comparison.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
        os.environ['MPLCONFIGDIR']=str(D/'mpl')
        import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,4))
        ax.barh([r['model'] for r in table],[r['macro_f1'] for r in table],color='#126961')
        ax.set(xlim=(0,1),xlabel='Macro F1 on covered records',title='Single-rater sentiment comparison')
        fig.tight_layout();fig.savefig(target/'comparison.png',dpi=160);plt.close(fig)
    print('Private comparison folder:',target)
def measure(rows,pred,name,scores,kappa):
    pairs=[(r,p) for r,p in zip(rows,pred,strict=True) if p is not None]
    if not pairs:raise ValueError('No predictions')
    ref,p=map(list,zip(*pairs))
    coverage=len(p)/len(rows)
    stats={'full':scores(ref,p),'binary_gold':scores(ref,p,True),'coverage':coverage,'abstention':1-coverage,
           'gold_coverage':len(rows)/500,'human_model':kappa([r['label'] for r in ref],p)}
    m=stats['full']['sample']
    return stats,dict(model=name,n=len(p),coverage=coverage,abstention=1-coverage,**stats['human_model'],**{k:m[k] for k in ['accuracy','macro_f1','weighted_f1','balanced_accuracy']})
if __name__=='__main__':run()
