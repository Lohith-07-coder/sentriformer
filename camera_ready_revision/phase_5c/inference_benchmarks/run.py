import sys,copy,os,gc,psutil
sys.path[:0]=['private/phase5c/deps','camera_ready_revision/phase_5b/embeddings','camera_ready_revision/phase_5c/qwen_baseline']
from benchmark import *
import onnxruntime as ort
import onnx
from sklearn.metrics import f1_score
from torch import nn
N=100
class Classifier(nn.Module):
    def __init__(self,m):
        super().__init__();self.m=m
    def forward(self,input_ids,attention_mask):
        a=self.m(input_ids=input_ids,attention_mask=attention_mask)
        return tuple(a[k] for k in ('encoder_last_hidden_state','category_logits','csat_logits','sentiment_logits','urgency_score'))
def summary(times,n):
    return dict(mean_ms=np.mean(times),median_ms=np.median(times),p95_ms=np.percentile(times,95),p99_ms=np.percentile(times,99),rows_second=n*1000/np.mean(times))
def sync(dev):
    if dev=='cuda':torch.cuda.synchronize()
def measure(fn,n,dev):
    for _ in range(4):fn()
    times=[]
    for _ in range(N):
        sync(dev);start=time.perf_counter();fn();sync(dev);times.append(1000*(time.perf_counter()-start))
    return summary(times,n)
def quant(m):
    spec={k:torch.ao.quantization.default_dynamic_qconfig for k,v in m.named_modules() if isinstance(v,nn.Linear) and k!='lm_head'}
    return torch.ao.quantization.quantize_dynamic(m,spec,inplace=False)
def launch(mode):
    gpu=mode in ('fp32_gpu','fp16_gpu');dev='cuda' if gpu else 'cpu'
    torch.set_num_threads(3)
    route,reply=sample()
    cs=pq.read_table(data('csat','val')).to_pylist()
    assert sha(data('csat','val'))==read(R/'configurations/schedule.json')['hashes']['private/phase5a/val.parquet']
    ctx=read(O/'qwen.json')['contexts']
    fp,_=load();fp=fp.cpu();cfg=fp.config
    del fp
    torch.cuda.empty_cache()
    t=AutoTokenizer.from_pretrained(str(T),local_files_only=True)
    def encode(texts,L=128):
        b=t(texts,truncation=True,padding=True,max_length=L,return_tensors='pt')
        return b.input_ids.to(dev),b.attention_mask.to(dev)
    path=C
    def adapter(m):
        if mode=='int8_cpu':return quant(m)
        return m.half() if mode=='fp16_gpu' else m
    if mode in ('fp16_gpu','int8_cpu'):
        m=SentriFormerForMultiTask(cfg).eval()
        raw=torch.load(C,map_location='cpu',weights_only=True);m.load_state_dict(raw.get('model_state_dict',raw))
        m=adapter(m);path=O/(mode+'.pt')
        torch.save(m.state_dict(),path);del m,raw
    if gpu:torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    model=adapter(SentriFormerForMultiTask(cfg).eval())
    raw=torch.load(path,map_location='cpu',weights_only=True)
    model.load_state_dict(raw.get('model_state_dict',raw),strict=True)
    del raw
    model=model.to(dev).eval();sync(dev)
    load_time=time.perf_counter()-start
    assert model.lm_head.weight is model.sentriformer.encoder.embed_tokens.weight is model.sentriformer.decoder.embed_tokens.weight
    def heads(h,mask):
        p=pool_encoder_states(h,mask).to(model.lm_head.weight.dtype)
        s=model.sentiment_head(p)
        return [model.category_head(p),model.csat_head(p),s['sentiment_logits'],s['urgency_score']]
    def encoder(ids,mask):return model.sentriformer.encoder(input_ids=ids,attention_mask=mask)
    def classify(ids,mask):
        h=encoder(ids,mask)
        return [h,*heads(h,mask)]
    extra={}
    if mode=='onnx_cpu':
        path=O/'classifier.onnx'
        names=['ids','mask','hidden','routing','csat','sentiment','urgency']
        axes={name:({0:'batch',1:'length'} if i<3 else {0:'batch'}) for i,name in enumerate(names)}
        torch.onnx.export(Classifier(model).eval(),encode(ctx[:2]),str(path),input_names=names[:2],output_names=names[2:],dynamic_axes=axes,opset_version=17)
        onnx.checker.check_model(str(path))
        opts=ort.SessionOptions();opts.intra_op_num_threads=3
        start=time.perf_counter()
        sess=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        extra=dict(onnx_load_s=time.perf_counter()-start,onnx=onnx.__version__,ort=ort.__version__,decoder='PyTorch FP32',fallback_bytes=C.stat().st_size)
        def classify(ids,mask):return [torch.from_numpy(v) for v in sess.run(None,dict(ids=ids.numpy(),mask=mask.numpy()))]
    result=dict(mode=mode,bytes=path.stat().st_size,torch_load_s=load_time,latency={},**extra)
    start=time.perf_counter()
    with torch.inference_mode():
        def run(texts,L):
            out=[classify(*encode(texts[i:i+16],L))[1:] for i in range(0,len(texts),16)]
            return [torch.cat(list(c)).float().cpu().numpy() for c in zip(*out)]
        values=run([r['text'][:1200] for r in route],256)
        cslog=run([r['text'] for r in cs],128)[1]
        preds=[values[0],cslog,values[2],values[3]]
        assert all(np.isfinite(a).all() for a in preds)
        for name,a,y,k in [('routing',values[0],[r['label'] for r in route],33),('csat',cslog,[r['csat_score']-1 for r in cs],5)]:
            result[name]=dict(accuracy=np.mean(a.argmax(1)==y),macro_f1=f1_score(y,a.argmax(1),labels=range(k),average='macro',zero_division=0))
        generated=[]
        for i in range(0,100,8):
            ids,mask=encode(ctx[i:i+8],256)
            tokens=decode(model,classify(ids,mask)[0],mask,48)
            generated.extend(t.batch_decode(tokens,skip_special_tokens=True))
        result['reply_unigram_f1']=np.mean([compare(x,r['response']) for x,r in zip(generated,reply)])
        if mode=='fp32_cpu':np.savez(O/'reference.npz',*preds,reply=generated)
        ref=np.load(O/'reference.npz')
        result['reply_exact_agreement']=np.mean(ref['reply']==generated)
        result['deviation']=[dict(max_abs=float(np.abs(a-ref[f'arr_{j}']).max()),mean_abs=float(np.abs(a-ref[f'arr_{j}']).mean())) for j,a in enumerate(preds)]
        for n in [1,8,16,32]:
            texts=ctx[:n]
            ids,mask=encode(texts)
            h=classify(ids,mask)[0]
            functions={'tokenize':lambda:t(texts,truncation=True,max_length=128,padding=True,return_tensors='pt'),'classification':lambda:classify(ids,mask),'decode8':lambda:decode(model,h,mask,8)}
            if mode!='onnx_cpu':functions.update(encoder=lambda:encoder(ids,mask),heads=lambda:heads(h,mask))
            result['latency'][n]={name:measure(fn,n,dev if name!='tokenize' else 'cpu') for name,fn in functions.items()}
            print(mode,n,result['latency'][n]['classification']['median_ms'])
        result.update(seconds=time.perf_counter()-start,peak_process_MiB=psutil.Process().memory_info().peak_wset/2**20,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20 if gpu else None)
        save(D/'results'/(mode+'.json'),result)
if __name__=='__main__':
    import subprocess
    if len(sys.argv)>1:launch(sys.argv[1])
    else:
        for mode in ['fp32_cpu','fp32_gpu','fp16_gpu','int8_cpu','onnx_cpu']:
            if (D/'results'/(mode+'.json')).exists():continue
            with (O/(mode+'.log')).open('w') as log:
                r=subprocess.run([sys.executable,'-u',__file__,mode],stdout=log,stderr=log)
            print(mode,r.returncode)

