"""Validate a full Label Studio JSON export, including unfinished tasks."""
from collections import Counter
from convert_tasks import check
LABELS=['Positive','Negative','Neutral','Ambiguous','Unusable']
def validate(tasks,expected):
    lookup={x['data']['sample_id']:x['data'] for x in expected}
    check(len(lookup)==len(expected),'Duplicate source ID')
    output=[];authors=set()
    for t in tasks:
        data=t['data'];sid=data['sample_id']
        check(lookup.pop(sid,None)==data,'Duplicate or unexpected ID, or altered text')
        check(not any(t.get(k) for k in ('predictions','total_predictions','predictions_results','predictions_model_versions')),'Prediction in blind project')
        annotations=t.get('annotations',[])
        check(isinstance(annotations,list),'Use full JSON export with annotations')
        valid=[a for a in annotations if not a.get('was_cancelled')]
        check(len(valid)<=1,'Duplicate submissions')
        a=valid[0] if valid else (annotations[-1] if annotations else {})
        check(not any(x.get('prediction') or x.get('model_version') or x.get('import_id') for x in annotations),'Pre-annotation contamination')
        result={}
        for item in a.get('result') or []:
            k=item['from_name']
            check(k in ('sentiment','confidence','notes') and item['to_name']=='complaint' and k not in result,'Invalid or duplicate field')
            check(item.get('origin','manual') in ('manual',None),'Non-manual annotation')
            values=item['value'].get('text' if k=='notes' else 'choices',[])
            check(len(values)==1 and isinstance(values[0],str),'Malformed answer')
            result[k]=values[0]
        label=result.get('sentiment','');conf=result.get('confidence','')
        check(not label or label in LABELS,'Invalid sentiment')
        check(not conf or conf in ('High','Medium','Low'),'Invalid confidence')
        if valid:
            author=a.get('completed_by')
            if isinstance(author,dict):author=author.get('id')
            if author is not None:authors.add(author)
        status=('skipped' if a.get('was_cancelled') else 'completed' if valid and label and conf else
                'incomplete' if valid or t.get('draft_exists') or t.get('drafts') else 'pending')
        output.append(dict(sample_id=sid,status=status,label=label,confidence=conf,notes=result.get('notes',''),
            created_at=a.get('created_at'),updated_at=a.get('updated_at'),draft=bool(t.get('drafts') or t.get('draft_exists')),skips=sum(bool(x.get('was_cancelled')) for x in annotations)))
    check(not lookup,'Missing records. Include all tasks in JSON export.')
    check(len(authors)<=1,'Expected one human annotator')
    return sorted(output,key=lambda r:r['sample_id'])
def counts(rows):
    done=[r for r in rows if r['status']=='completed']
    labels=Counter(r['label'] for r in done)
    return dict(total=len(rows),completed=len(done),remaining=len(rows)-len(done),percent=round(100*len(done)/len(rows),2),
        **{k:labels[k] for k in LABELS},**{k:sum(r['status']==k for r in rows) for k in ('pending','incomplete','skipped')})
