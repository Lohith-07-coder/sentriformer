"""Check core file counts and required fields without printing dataset rows."""
from pathlib import Path
import json

if not __debug__:
    raise RuntimeError("Run without -O to enable assertions")
import pyarrow.parquet as pq
import pyarrow.compute as pc

root = Path(__file__).resolve().parents[3] / 'sentriformer/data'
stats = json.loads((root/'corpus_stats_local.json').read_text())
assert stats['leakage_audit']['is_strictly_leakage_free']
assert sum(stats['sources'].values()) == stats['total_canonical_records']
for split in ['train','val','test']:
    expected = stats['splits'][split]['count']
    for task in ['','classification','dialogue','csat']:
        path = root/'supervised'/f'{task}_{split}.parquet' if task else root/f'{split}.parquet'
        file = pq.ParquetFile(path)
        n = file.metadata.num_rows
        assert 0 < n <= expected and (task or n == expected)
        columns = ['split','id'] + {'':['text','group_id','source'],'classification':['product','text'],'dialogue':['context','response'],'csat':['csat_score','text']}[task]
        count = 0
        for batch in file.iter_batches(batch_size=16384,columns=columns):
            assert pc.all(pc.equal(batch.column('split'),split)).as_py()
            for name in columns:
                col = batch.column(name)
                assert not col.null_count, (path,name)
                if name == 'csat_score':
                    assert pc.min(col).as_py() >= 1 and pc.max(col).as_py() <= 5
                else:
                    assert pc.min(pc.binary_length(col)).as_py() > 0
            count += batch.num_rows
        assert count == n
        print(path.name,n,flush=True)
