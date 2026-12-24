"""Run after the Phase 2 validator. Hash keys and candidate text stay in private/."""
import duckdb,json,csv,itertools
from pathlib import Path
from rapidfuzz.fuzz import ratio
P=Path(__file__).parent
D=Path("private/phase4")
db=duckdb.connect(str(D/"audit.duckdb"))
q=db.execute
q("set threads=3; set memory_limit='2100MB'; set preserve_insertion_order=false; set temp_directory='private/phase4/spill'")
base='sentriformer/data/'
splits=['train','val','test']
old=json.load(open('sentriformer/wsp_runs/eval_full/T4d_test/metrics.json'))
taxonomy=json.load(open(base+'supervised/classification_labels.json'))['label2id']
def dump(name,data):
    (P/name).write_text(json.dumps(data,indent=2),encoding='utf8')
def write(name,rows):
    with (P/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
report={}
for task,col,label in [('canonical','text','source'),('classification','text','product'),('csat','text','csat_score'),('dialogue','context','response')]:
    print(task,flush=True)
    folder=base+('supervised/'+task+'_' if task!='canonical' else '')
    inp='['+','.join("'"+folder+s+".parquet'" for s in splits)+']'
    extra='hash(group_id)' if task in ('canonical','dialogue') else 'NULL'
    lab='hash(response)' if task=='dialogue' else label
    s=f"""create or replace table keys_{task} as select split as part,id as rid, {extra} as gid,
    hash({col}) as exactkey,hash(norm) as normkey,{lab} as target,hash({col},{lab}) as pairkey
    from (select *,trim(regexp_replace(lower({col}),'[^a-z0-9]+',' ','g')) as norm from read_parquet({inp}))"""
    q(s)
    table='keys_'+task
    stats=report[task]={}
    for field in ['rid','exactkey','normkey','pairkey']+(['gid'] if extra!='NULL' else []):
        print(field)
        # One row per distinct key. One record may occur in more than two splits.
        expr=','.join(f"count(*) filter(part='{p}') as n{i}" for i,p in enumerate(splits))
        a=q(f"""with t as (select {field},{expr} from {table} group by 1)
        select sum(n0-1) filter(n0>1),sum(n1-1) filter(n1>1),sum(n2-1) filter(n2>1),
        count(*) filter(n0>0 and n1>0),count(*) filter(n0>0 and n2>0),count(*) filter(n1>0 and n2>0) from t""").fetchone()
        stats[field]=dict(zip(['excess_train','excess_val','excess_test','train_val','train_test','val_test'],[int(x or 0) for x in a]))
    stats['multi_target_normalized_keys']=q(f"select count(*) from (select normkey from {table} group by 1 having min(target)<>max(target))").fetchone()[0]
    if task!='dialogue':
        dist=q(f"select target,part,count(*),count(distinct normkey) from {table} group by 1,2 order by 1,2").fetchall()
        stats['counts']={str(l):{p:n for a,p,n,u in dist if a==l} for l in sorted(set(x[0] for x in dist))}
    if task in ('classification','csat'):
        labels=taxonomy if task=='classification' else {i:i-1 for i in range(1,6)}
        counts=stats['counts']
        stats['unexpected_labels']=sorted(set(counts)-set(map(str,labels)))
        top=max(v['train'] for v in counts.values() if 'train' in v)
        total=sum(v.get('train',0) for v in counts.values())
        rows=[]
        for label,idx in labels.items():
            h=old['category_len512' if task=='classification' else 'csat']
            name=label if task=='classification' else f'{label} star'
            v=h['per_class'][name]
            ns={p:counts.get(str(label),{}).get(p,0) for p in splits}
            n=ns['train']
            action=('audit taxonomy and collect genuine examples' if v['recall']==0 or n<500 else
                    'compare balanced sampling and focal loss' if n<top/20 else 'retain and inspect confusion')
            rows.append(dict(id=idx,label=label,**ns,unique_normalized_train=sum(u for a,p,_,u in dist if p=='train' and a==label),train_pct=100*n/total,max_to_class=top/n if n else None,**{'historical_'+k:v[k] for k in ['precision','recall','f1','support']},historical_predictions=h['pred_distribution'][name],action=action if task=='classification' else 'compare ordinal and weighted losses'))
        write('routing_distribution.csv' if task=='classification' else 'csat_distribution.csv',rows)
    dump('leakage_report.json',report)
print('near duplicate screening')
# Scalable blocking on two ends. Only neighbouring strings in a block are compared.
q("""create or replace table blocks as select split as part, norm, hash(norm) as nk from
(select split, trim(regexp_replace(regexp_replace(lower(text),'@[a-z0-9_]+|[0-9]+',' ','g'),'[^a-z]+',' ','g')) as norm
from read_parquet(['sentriformer/data/train.parquet','sentriformer/data/val.parquet','sentriformer/data/test.parquet'])) where length(norm)>=45""")
q("create or replace table near_pairs(a ubigint,b ubigint,x varchar,y varchar)")
for side in ('left','right'):
    # Candidate blocks sized 2..100 avoid quadratic template clusters.
    cur=q(f"""with b as (select *,hash({side}(norm,32)) as bucket from blocks),
    c as (select *,count(*) over(partition by bucket) as n,lag(norm) over w as prev,lag(part) over w as prevpart from b
    window w as (partition by bucket order by norm,part))
    select norm,prev,part,prevpart from c where n between 2 and 100 and prev is not null and norm<>prev and least(length(norm),length(prev))>=0.9*greatest(length(norm),length(prev))""")
    import pyarrow as pa,pyarrow.parquet as pq
    path=D/(side+'.parquet')
    with pq.ParquetWriter(path,pa.schema([(n,pa.string()) for n in ['a','b','x','y']])) as writer:
        while batch:=cur.fetchmany(4096):
            selected=[(a,b,*sorted([x,y])) for a,b,x,y in batch if ratio(a,b,score_cutoff=95)>=95]
            if selected:writer.write_table(pa.table(dict(zip(['a','b','x','y'],zip(*selected)))))
    q(f"insert into near_pairs select hash(a),hash(b),x,y from '{path.as_posix()}'")
report['near_pairs_lower_bound']={a+'_'+b:n for a,b,n in q("select x,y,count(*) from (select distinct * from near_pairs) group by 1,2").fetchall()}
validation=D/'validation.json'
if validation.exists():
    v=json.loads(validation.read_text())
    report['phase2_checks']={k:{'overlap':t.get('leakage',{}),'splits':{s:{key:value for key,value in r.items() if key in ['duplicates','schema_ok','status','num_rows','missing_required_columns','unknown_labels']} for s,r in t['splits'].items()}} for k,t in v['tasks'].items()}
dump('leakage_report.json',report)
print('complete')
