from core import *
import duckdb,pyarrow as pa
from sample_frame import key
from guard_training import guard
db=duckdb.connect(config={'threads':2,'memory_limit':'1400MB'})
inventory=read(R.parent/'phase_4/dataset_inventory.json')
def sample(kind,s,n,seed):
    path=f'sentriformer/data/supervised/{kind}_{s}.parquet'
    assert sha(path)==inventory[path]['sha256']
    pf=pq.ParquetFile(path)
    keep=np.sort(np.random.default_rng(seed).choice(pf.metadata.num_rows,n,replace=False))
    rows=[];off=0
    for batch0 in pf.iter_batches(8192):
        ix=keep[(keep>=off)&(keep<off+len(batch0))]-off
        rows.extend(batch0.take(pa.array(ix)).to_pylist());off+=len(batch0)
    return rows
labels=read(S/'data/supervised/classification_labels.json')['label2id']
excluded=read('private/human_annotation/sentiment/excluded_from_training.json')
seen=set()
for r in excluded:seen.update([r['id'],r['group_id'],r['key']])
for s in ['val','train']:
    canonical=f'sentriformer/data/{s}.parquet'
    assert sha(canonical)==inventory[canonical]['sha256']
    cs=pq.read_table(data('csat',s)).to_pylist()
    for r in cs:seen.update([r['id'],r['group_id'],key(r['text']).hex()])
    candidates=pa.Table.from_pylist(sample('classification',s,10000 if s=='val' else 30000,123 if s=='val' else 486))
    joined=db.sql(f"select a.*,b.group_id from candidates a join '{canonical}' b using(id) order by a.id").to_arrow_table()
    assert len(joined)==len(candidates)
    for task,collection in [('routing',joined.to_pylist()),('reply',sample('dialogue',s,800 if s=='val' else 4096,486))]:
        rows=[]
        for r in collection:
            tags={r['id'],r['group_id'],key(r.get('text',r.get('context'))).hex()}
            if task=='reply':tags.add(key(r['response']).hex())
            else:r['label']=labels[r['product']]
            if seen&tags:continue
            seen.update(tags);rows.append(r)
        pq.write_table(pa.Table.from_pylist(rows),data(task,s))
        guard([data(task,s)])
        print(task,s,len(rows))

