from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'camera_ready_revision/phase_4')
from sample_frame import key
import pyarrow.parquet as pq
D=Path('private/human_annotation/sentiment')
def fingerprint():
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in [D/'private_mapping.json',D/'sampling_manifest.json',D/'excluded_from_training.json']]+[hashlib.file_digest(open('sentriformer/data/'+s+'.parquet','rb'),'sha256').hexdigest() for s in ('train','val')]
if __name__=='__main__':
    rows=json.loads((D/'private_mapping.json').read_text())
    ids={r['id'] for r in rows}
    groups={r['group_id'] for r in rows}
    keys={r['key'] for r in rows}
    for s in ['val','train']:
        count=0
        for batch in pq.ParquetFile('sentriformer/data/'+s+'.parquet').iter_batches(8192,columns=['id','group_id','text','response']):
            a,b,c,d=[x.to_pylist() for x in batch.columns]
            if ids.intersection(a) or groups.intersection(b) or any(key(t).hex() in keys for col in (c,d) for t in col if t):raise ValueError('Study overlap')
            count+=len(a)
        print(s,count)
    Path('private/phase5a/screen.json').write_text(json.dumps(fingerprint()))

