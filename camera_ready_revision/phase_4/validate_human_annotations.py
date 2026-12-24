"""Validate blinded returns against the frozen private mapping. Never alter input workbooks."""
import argparse,csv,json
from pathlib import Path
from collections import Counter
import pyarrow as pa,pyarrow.parquet as pq
from openpyxl import load_workbook
from prepare_sentiment_annotation import D,LABELS,CONF,HEAD,book,safe
from calculate_sentiment_agreement import agreement

def read(path,expected,decision=False):
    if path.suffix.lower()=='.xlsx':
        wb=load_workbook(path,read_only=True,data_only=False)
        rows=[tuple(r[:7]) for r in wb.active.values]
        wb.close()
    elif path.suffix.lower()=='.csv':
        with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.reader(f))
    else:raise ValueError('Use CSV or XLSX')
    if not rows or list(rows[0])!=HEAD:raise ValueError('Unexpected headers')
    result={}
    for j,row in enumerate(rows[1:],2):
        if not any(row):continue
        if len(row)!=7:raise ValueError(f'Invalid row {j}')
        key,text,label,conf,amb,note,status=row
        if key not in expected or key in result:raise ValueError(f'Unknown or repeated ID on row {j}')
        if text!=safe(expected[key]['text']):raise ValueError(f'Changed text at row {j}')
        if label not in LABELS or conf not in CONF or amb not in ('Yes','No'):raise ValueError(f'Missing or invalid choice at row {j}')
        if (amb=='Yes')!=(label==LABELS[3]):raise ValueError(f'Inconsistent ambiguity at row {j}')
        if decision and not str(note or '').strip():raise ValueError(f'Adjudication reason required at row {j}')
        if isinstance(note,str) and note.startswith('='):raise ValueError('Formula comments are forbidden')
        result[key]=dict(label=label,confidence=conf,ambiguity=amb,comment=note or "")
    if set(result)!=set(expected):raise ValueError(f'Missing {len(set(expected)-set(result))} IDs')
    return result

def validate(stage,paths,out,decisions=None,root=D):
    if len(set(p.resolve() for p in paths))!=3:raise ValueError('Supply three distinct returns')
    mapping=json.loads((root/'private_mapping.json').read_text(encoding='utf8'))
    expected={r['sample_id']:r for r in mapping if r['stage']==stage}
    if not expected:raise ValueError('No such study stage')
    individual=[read(p,expected) for p in paths]
    ratings={k:[r[k]['label'] for r in individual] for k in expected}
    report=agreement(list(ratings.values()))
    disputed={k:expected[k] for k,v in ratings.items() if len(set(v))>1 or v[0] not in LABELS[:3]}
    resolved=read(decisions,disputed,True) if decisions else {}
    out.mkdir(parents=True,exist_ok=False)
    (out/'individual.json').write_text(json.dumps(individual,ensure_ascii=False),encoding='utf8')
    (out/'decisions.json').write_text(json.dumps(resolved,ensure_ascii=False),encoding='utf8')
    if disputed:book(out/'disagreements.xlsx',list(disputed.values()))
    else:
        from openpyxl import Workbook
        w=Workbook();w.active.append(HEAD);w.save(out/'disagreements.xlsx')
    with (out/'annotator_agreement.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['pair','raw','cohen_kappa']);w.writeheader();w.writerows(report['pairs'])
    gold=[];counts=Counter()
    with (out/'adjudicated_sentiment.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['sample_id','A','B','C','majority_proposal','final','status'])
        for k,v in ratings.items():
            proposal,n=Counter(v).most_common(1)[0]
            final=v[0] if k not in disputed else resolved.get(k,{}).get('label')
            status='pending' if not final else 'included' if final in LABELS[:3] else 'excluded'
            w.writerow([k,*v,proposal if n>=2 else '',final,status]);counts[status]+=1
            if status=='included':
                r=expected[k];gold.append(dict(sample_id=k,text=r['text'],label=final,stage=stage,weight=r['weight'],stratum=r['stratum']))
    schema=pa.schema([('sample_id',pa.string()),('text',pa.string()),('label',pa.string()),('stage',pa.string()),('weight',pa.float64()),('stratum',pa.string())])
    pq.write_table(pa.Table.from_pylist(gold,schema=schema),out/'sentiment_gold_evaluation.parquet')
    report.update(stage=stage,review_required=len(disputed),status=dict(counts),choices=dict(Counter(x for v in ratings.values() for x in v)))
    (out/'annotation_quality_report.json').write_text(json.dumps(report,indent=2))
    print(stage,dict(counts));return report
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,choices=['pilot','main','development'])
    p.add_argument('--files',nargs=3,type=Path,required=True)
    p.add_argument('--decisions',type=Path)
    args=p.parse_args()
    out=D/'results'/args.stage/('final' if args.decisions else 'initial')
    validate(args.stage,args.files,out,args.decisions)
