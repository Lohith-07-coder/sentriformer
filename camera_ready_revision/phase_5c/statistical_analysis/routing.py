"""Paired validation audit. Never export prompts."""
import sys,json,random
from pathlib import Path
from scipy.stats import binomtest
import pyarrow.parquet as pq
import numpy as np
R=Path(__file__).resolve().parents[1]
q=json.loads(Path('private/phase5c/qwen.json').read_text(encoding='utf8'))
rows=random.Random(486).sample(pq.read_table('private/phase5b/routing_val.parquet').to_pylist(),100)
labels=json.loads(Path('sentriformer/data/supervised/classification_labels.json').read_text())['label2id']
src={r['id']:r['source'] for r in pq.read_table('sentriformer/data/val.parquet',columns=['id','source']).to_pylist()}
assert len(set(r['group_id'] for r in rows))==100
s=np.array([src[r['id']] for r in rows])
y=np.array([r['label'] for r in rows])
a=np.array(q['sentri']['category'])==y
b=np.array([labels.get(r['routing']['value'],-1) for r in q['answers']])==y
assert a.sum()==69 and b.sum()==20
def result(mask):
    delta=a[mask].astype(int)-b[mask].astype(int)
    boot=np.random.default_rng(486).choice(delta,(2000,len(delta))).mean(1)
    n=int(np.count_nonzero(delta))
    return dict(n=len(delta),t5a=float(a[mask].mean()),qwen=float(b[mask].mean()),t5a_minus_qwen_ci=np.percentile(boot,[2.5,97.5]).tolist(),mcnemar_exact=binomtest(int((delta>0).sum()),n).pvalue if n else 1.)
report={'overall':result(np.ones(100,bool)),'sources':{k:result(s==k) for k in sorted(set(s.tolist()))}}
print(report)
(R/'results/routing_paired.json').write_text(json.dumps(report,indent=2))

