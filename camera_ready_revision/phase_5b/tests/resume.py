"""Small two-step interrupted vs uninterrupted GPU optimizer test."""
import sys,tempfile
sys.path.insert(0,'camera_ready_revision/phase_5b/multitask_learning')
import engine as e
from engine import P,torch,datasets,train,save,R,time
ds=datasets()
with tempfile.TemporaryDirectory(dir=P) as d:
    path=e.Path(d)/'resume.pt'
    result=train('M2',42,2,ds,resume=path)
    state=torch.load(path,map_location='cpu',weights_only=True)
    expected={k:v.clone() for k,v in state['model'].items()}
    assert state['step']==2
    again=train('M2',42,2,ds,resume=path)
    assert again['steps']==0
    try:train('M2',123,2,ds,resume=path)
    except ValueError as error:assert 'Incompatible' in str(error)
    else:raise AssertionError('Expected incompatible seed rejection')
    assert all(torch.equal(v,expected[k]) for k,v in torch.load(path,map_location='cpu',weights_only=True)['model'].items())
    save(R/'results/recovery.json',dict(completed_reload=True,changed_seed_rejected=True,seconds=result['seconds']))
    print('PASS completed checkpoint reload and incompatible seed rejection')

