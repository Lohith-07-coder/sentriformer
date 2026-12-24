"""Live, self-contained artificial project. Never touches a study task."""
import uuid,copy
from create_projects import API
from validate_annotations import validate,counts
from local import D,write,read
api=API()
title='SentriFormer synthetic test '+uuid.uuid4().hex[:10]
entries=[{'data':{'sample_id':'fixture'+str(i),'text':'Synthetic form test '+str(i)}} for i in range(3)]
pid=api.ensure('fixture',title,entries)
assert pid not in read(D/'projects.json').values()
try:
    assert api.ensure('fixture',title,entries)==pid
    tasks=api.tasks(pid)
    assert len(tasks)==3
    result=[dict(from_name=k,to_name='complaint',type='choices',value={'choices':[v]}) for k,v in [('sentiment','Ambiguous'),('confidence','Medium')]]
    api.call(f"tasks/{tasks[0]['id']}/annotations/",'POST',json={'result':result})
    api.call(f"tasks/{tasks[1]['id']}/annotations/",'POST',json={'result':[],'was_cancelled':True})
    raw=api.tasks(pid)
    rows=validate(raw,entries);c=counts(rows);print(c)
    assert c['completed']==1 and c['skipped']==1 and c['pending']==1
    raw.sort(key=lambda t:t['id']!=tasks[0]['id'])
    def reject(data):
        try:validate(data,entries)
        except ValueError:return
        raise AssertionError('Invalid fixture accepted')
    reject(raw[:-1]);reject(raw+raw[:1])
    bad=copy.deepcopy(raw);bad[0]['data']['text']='altered';reject(bad)
    bad=copy.deepcopy(raw);bad[0]['predictions']=[{}];reject(bad)
    bad=copy.deepcopy(raw);bad[0]['annotations']*=2;reject(bad)
    bad=copy.deepcopy(raw);bad[0]['annotations'][0]['result'][0]['value']['choices']=['invalid'];reject(bad)
    bad=copy.deepcopy(raw);bad[0]['annotations'][0]['result']=result[:1]
    assert counts(validate(bad,entries))['incomplete']==1
    print('PASS submission, export, skip, missing task, duplicate ID/submission, confidence, prediction, text and label checks')
finally:
    if api.call(f'projects/{pid}/')['title']==title:api.call(f'projects/{pid}/','DELETE')
