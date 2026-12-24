from core import *
import pyarrow as pa
from transformers import AutoModelForSequenceClassification
# Probe on a deterministic subset of cleared training inputs only.
a=pq.read_table(data('routing','train'))
rows=random.Random(91).sample(a.to_pylist(),512)
for r in rows:del r['label']
path=data('sentiment','train')
pq.write_table(pa.Table.from_pylist(rows),path)
guard([path])
m,t=load()
extract(m,t,'sentiment','train')
del m
rev='714eb0fa89d2f80546fda750413ed43d93601a13'
loc=Path.home()/'.cache/huggingface/hub/models--distilbert--distilbert-base-uncased-finetuned-sst-2-english/snapshots'/rev
tok=AutoTokenizer.from_pretrained(str(loc),local_files_only=True)
teacher=AutoModelForSequenceClassification.from_pretrained(str(loc),local_files_only=True).eval().cuda()
assert teacher.config.id2label=={0:'NEGATIVE',1:'POSITIVE'}
targets=[]
t0=time.perf_counter()
with torch.inference_mode():
    for i in range(0,len(rows),16):
        logits=teacher(**batch(tok,[r['text'] for r in rows[i:i+16]],128)).logits
        targets.extend((2*logits.argmax(1)).tolist())
save(P/'diagnostic_only.json',dict(sha256=sha(path),revision=rev,targets=targets))
save(R/'results/teacher_probe.json',dict(revision=rev,seconds=time.perf_counter()-t0,counts=np.bincount(targets,minlength=3).tolist()))

