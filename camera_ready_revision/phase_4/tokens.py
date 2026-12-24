"""Count the canonical pretraining sequence once, before stochastic corruption."""
import os, json, math
from pathlib import Path
from collections import Counter, defaultdict
os.environ.setdefault("RAYON_NUM_THREADS","5")
import pyarrow.parquet as pq
from tokenizers import Tokenizer
out=Path(__file__).parent
t=Tokenizer.from_file("sentriformer/tokenizer/sentritokenizer_v1/tokenizer.json")
t.no_padding()
t.no_truncation()
def summary(h):
    n=sum(h.values())
    def q(f):
        sofar=0
        for l in sorted(h):
            sofar+=h[l]
            if sofar>=math.ceil(n*f): return l
    before=sum(l*k for l,k in h.items())
    after=sum(min(l,512)*k for l,k in h.items())
    return dict(rows=n,tokens=before,capped_tokens=after,mean=before/n,capped_mean=after/n,
        median=q(.5),p90=q(.9),p95=q(.95),p99=q(.99),max=max(h),
        truncated_pct=100*sum(k for l,k in h.items() if l>512)/n,
        fixed512_padding_pct=100*(1-after/(512*n)))
if __name__=="__main__":
    hist=defaultdict(Counter)
    for split in ("val","test","train"):
        path=Path("private/phase4")/(split+"_lengths.json")
        source=Path('sentriformer/data')/(split+'.parquet')
        if path.exists() and path.stat().st_mtime > max(source.stat().st_mtime,Path('sentriformer/tokenizer/sentritokenizer_v1/tokenizer.json').stat().st_mtime):
            for key,h in json.loads(path.read_text()).items():
                hist[key].update({int(l):v for l,v in h.items()})
            continue
        local=defaultdict(Counter)
        for j,b in enumerate(pq.ParquetFile("sentriformer/data/"+split+".parquet").iter_batches(1024,columns=["source","text","response"])):
            sources,txt,resp=[c.to_pylist() for c in b.columns]
            seq=[x+" </s> "+y if y and y.strip() else x for x,y in zip(txt,resp)]
            for src,enc in zip(sources,t.encode_batch_fast(seq,add_special_tokens=False)):
                for key in ["total",split,src,split+"/"+src]:local[key][len(enc)]+=1
            if j%100==0:print(split,j*1024)
        path.write_text(json.dumps(local))
        for key,h in local.items():hist[key].update(h)
    assert sum(hist["total"].values())==3533185
    result={k:summary(v) for k,v in hist.items()}
    result["histogram"]={k:dict(sorted(hist[k].items())) for k in ("train","test","val")}
    (out/"token_statistics.json").write_text(json.dumps(result,indent=2))
    print(result["total"])
