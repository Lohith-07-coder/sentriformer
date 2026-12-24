import json,hashlib,zipfile
from pathlib import Path
import pyarrow as pa, pyarrow.parquet as pq, pyarrow.csv as csv, pyarrow.compute as pc
out=Path(__file__).parent
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def scan(p):
    r={'bytes':p.stat().st_size,'sha256':digest(p)}
    if p.suffix=='.parquet':
        pf=pq.ParquetFile(p)
        r['schema']={f.name:str(f.type) for f in pf.schema_arrow}
        batches=pf.iter_batches(8192)
    elif p.suffix=='.csv':
        import csv as std
        with p.open(encoding='utf-8-sig',newline='') as f:names=next(std.reader(f))
        stream=csv.open_csv(p,read_options=csv.ReadOptions(block_size=4<<20),parse_options=csv.ParseOptions(newlines_in_values=True),convert_options=csv.ConvertOptions(column_types={n:pa.string() for n in names},strings_can_be_null=True,null_values=['']))
        r['schema']=names
        batches=stream
    else:return r
    r['rows']=0
    r['missing']={n:0 for n in r['schema']}
    for b in batches:
        r['rows']+=b.num_rows
        for n,col in zip(b.schema.names,b.columns):
            r['missing'][n]+=col.null_count
            if p.suffix=='.parquet' and pa.types.is_string(col.type):
                r['missing'][n]+=pc.sum(pc.equal(col,'')).as_py() or 0
    return r
if __name__=='__main__':
    result={}
    files=list(Path('sentriformer/data').rglob('*.parquet'))+list(Path('sentriformer').rglob('*.pt'))+[Path('sentriformer/tokenizer/sentritokenizer_v1/tokenizer.json'),Path('sentriformer/data/supervised/classification_labels.json')]
    files+=list(Path('rawdata').glob('*.csv'))+list(Path('rawdata/archive (1)').glob('*.csv'))+list(Path('rawdata').glob('*.zip'))
    for f in files:
        print(f)
        result[f.as_posix()]=scan(f)
        (out/'dataset_inventory.json').write_text(json.dumps(result,indent=2))
