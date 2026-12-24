"""Measure serial, warm, end-to-end inference. No gold inputs."""
import sys,time,threading,subprocess,json,statistics,random
from pathlib import Path
sys.path.insert(0,'camera_ready_revision/phase_4b/label_studio')
from ensemble import ai,MODEL,REV,decide,training,read,write,LABELS
import torch
from transformers import AutoModelForSequenceClassification as Auto,AutoTokenizer,BertweetTokenizer
P=Path('private/phase5a')
rows,_,digest=training()
texts=[r['text'] for r in rows]
def mem():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],creationflags=0x08000000).strip())
def classifier(folder,tokenizer,limit):
    tok=tokenizer.from_pretrained(str(folder),local_files_only=True)
    model=Auto.from_pretrained(str(folder),local_files_only=True).cuda().eval()
    @torch.inference_mode()
    def run(items):
        preds=[]
        for i in range(0,len(items),8):
            batch=tok(items[i:i+8],padding=True,truncation=True,max_length=limit,return_tensors='pt').to('cuda')
            preds.extend(dict(zip(LABELS,v)) for v in model(**batch).logits.softmax(-1).tolist())
        return preds
    return run
a=classifier(ai.D/'models/cardiff',AutoTokenizer,512)
b=classifier(MODEL,BertweetTokenizer,128)
a(texts[:8]);b(texts[:8]);ai.qwen(texts[0])
report={}
for arm in 'ABCDE':
    samples=[mem()]
    stop=threading.Event()
    def poll():
        while not stop.wait(.3):samples.append(mem())
    thread=threading.Thread(target=poll,daemon=True)
    thread.start()
    calls=0
    try:
        torch.cuda.synchronize()
        start=time.perf_counter()
        left=a(texts) if arm in 'ADE' else None
        right=b(texts) if arm in 'BDE' else None
        preds=[]
        for i,r in enumerate(rows):
            if arm in 'AB':
                p=(left or right)[i]
                outcome=max(p,key=p.get) if max(p.values())>=.7 else 'Abstain'
            elif arm=='C':
                q=ai.qwen(texts[i]);calls+=1
                outcome=q['sentiment'] if q['confidence']>=.7 else 'Abstain'
            else:
                p=left[i]
                proxy={'sentiment':max(p,key=p.get),'confidence':1.}
                def vote(q):
                    return decide(str(i),dict(r,roberta=p,qwen=q),right[i],digest)['consensus']
                outcome=vote(proxy)
                if arm=='D' or outcome not in LABELS:
                    outcome=vote(ai.qwen(texts[i]));calls+=1
            preds.append(outcome)
        torch.cuda.synchronize()
        seconds=time.perf_counter()-start
    finally:
        stop.set();thread.join()
    samples.append(mem())
    write(P/('timing_'+arm+'.json'),preds)
    covered=sum(x in LABELS for x in preds)
    report[arm]=dict(seconds=seconds,device_peak_MiB=max(samples),samples=len(samples),qwen_calls=calls,covered=covered,neutral=preds.count('Neutral'),review=len(rows)-covered)
    print(arm,report[arm])
    write(P/'timings.json',report)
for arm,metrics in report.items():
    metrics['seconds_saved_vs_full']=report['D']['seconds']-metrics['seconds']
write(Path(__file__).with_name('cascade_results.json'),report)

