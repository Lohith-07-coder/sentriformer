"""Fail closed on private holdouts. Apply before training, augmentation or calibration."""
from pathlib import Path
import argparse,json
import pyarrow.parquet as pq
from sample_frame import key

def guard(paths,exclusions=Path('private/human_annotation/sentiment/excluded_from_training.json')):
    frozen=json.loads(exclusions.read_text(encoding='utf8'))
    if len(frozen)!=600:raise ValueError("Incomplete holdout list")
    ids={r['id'] for r in frozen}
    groups={r['group_id'] for r in frozen}
    textkeys={r['key'] for r in frozen}
    for path in paths:
        pf=pq.ParquetFile(path)
        fields=set(pf.schema_arrow.names)
        cols=sorted(fields & {'id','group_id','text','context','response'})
        if 'id' not in cols or not fields.intersection({'context','text'}):raise ValueError('Require original IDs and input text')
        for b in pf.iter_batches(4096,columns=cols):
            for r in b.to_pylist():
                if r['id'] in ids or r.get('group_id') in groups or any(key(r[k]).hex() in textkeys for k in ('text','context','response') if r.get(k)):
                    raise ValueError('Holdout match. Quarantine affected data before use.')
        print('PASS',path.name)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path)
    guard(p.parse_args().paths)
