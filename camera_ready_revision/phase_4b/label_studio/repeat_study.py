"""Create a delayed blind repeat and score the same person's consistency."""
import random,datetime as dt,secrets
from collections import Counter
from local import D,write,read
from create_projects import API,TITLES
from validate_annotations import validate,counts
from export_annotations import csvfile
R=D/'repeat'
def kappa(a,b):
    n=len(a)
    observed=sum(x==y for x,y in zip(a,b,strict=True))/n
    x,y=Counter(a),Counter(b)
    expected=sum(x[k]*y[k] for k in x)/n**2
    return {'raw_agreement':observed,'cohen_kappa':(observed-expected)/(1-expected) if expected<1 else None}
def main():
    api=API();ids=read(D/'projects.json')
    source=read(D/'main/tasks.json')
    original=validate(api.tasks(ids['main']),source)
    if counts(original)['remaining']:
        print('Repeat locked until all main tasks are submitted.');return
    path=R/'protocol.json'
    if not path.exists():
        latest=max(dt.datetime.fromisoformat((x['updated_at'] or x['created_at']).replace('Z','+00:00')) for x in original)
        selected=random.SystemRandom().sample(original,100)
        write(path,dict(ready=(latest+dt.timedelta(days=7)).isoformat(),due=(latest+dt.timedelta(days=14)).isoformat(),
                 mapping={'R'+secrets.token_hex(8):r['sample_id'] for r in selected},original=original))
    study=read(path)
    if study['original']!=original:raise ValueError('Primary decisions changed after freeze')
    now=dt.datetime.now(dt.timezone.utc)
    if now<dt.datetime.fromisoformat(study['ready']):
        print('Repeat opens UTC',study['ready'],'target completion by',study['due']);return
    ref={r['data']['sample_id']:r['data']['text'] for r in source}
    tasks=[{'data':{'sample_id':alias,'text':ref[sid]}} for alias,sid in study['mapping'].items()]
    pid=api.ensure('repeat',TITLES['repeat'],tasks)
    repeats=validate(api.tasks(pid),tasks)
    if counts(repeats)['remaining']:return
    first={r['sample_id']:r['label'] for r in original}
    pairs=[dict(sample_id=study['mapping'][r['sample_id']],first=first[study['mapping'][r['sample_id']]],repeat=r['label']) for r in repeats]
    stats=kappa([r['first'] for r in pairs],[r['repeat'] for r in pairs])
    stats['n']=len(pairs)
    stats['after_target_window']=any(dt.datetime.fromisoformat(r['created_at'].replace('Z','+00:00'))>dt.datetime.fromisoformat(study['due']) for r in repeats)
    write(R/'consistency.json',stats)
    csvfile(R/'disagreements.csv',[r for r in pairs if r['first']!=r['repeat']],pairs[0].keys())
    print(stats)
if __name__=='__main__':main()
