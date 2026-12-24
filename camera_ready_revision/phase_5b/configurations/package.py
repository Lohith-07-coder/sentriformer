from pathlib import Path
import hashlib,sys,tempfile,zipfile,json,shutil,subprocess
sys.path.insert(0,'camera_ready_revision/phase_4')
from guard_training import guard
R=Path('camera_ready_revision/phase_5b')
S=Path('sentriformer')
P=Path('private/phase5b')
files=[Path(f'private/phase5a/{s}.parquet') for s in ['train','val']]+[P/f'{name}_{s}.parquet' for name in ['routing','reply'] for s in ['train','val']]
guard(files)
plan=dict(steps=10000,seeds=[0,42,123],modes=['M0','M1','M2','M3','M4'],hashes={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
(R/'configurations/schedule.json').write_text(json.dumps(plan,indent=2))
code="""import hashlib,json
from pathlib import Path
def guard(paths):
    expected=json.loads(Path('schedule.json').read_text())['hashes']
    for p in paths:
        if hashlib.sha256(p.read_bytes()).hexdigest()!=expected[p.as_posix()]:
            raise ValueError('File differs from source-side holdout clearance: '+p.name)
"""
zip_path=P/'Phase6-RTX4050.zip'
with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
    for p in [S/'__init__.py',S/'checkpoints/config.json',S/'data/supervised/classification_labels.json',S/'wsp_runs/FINAL_T5a/sentriformer_t5a.pt',R/'embeddings/core.py',R/'multitask_learning/engine.py',*(S/'tokenizer/sentritokenizer_v1').glob('*.json'),*(S/'model'/n for n in ['__init__.py','config.py','encoder.py','decoder.py','attention.py','feed_forward.py','multi_task_heads.py','sentriformer.py'])]:
        z.write(p)
    z.writestr('camera_ready_revision/phase_4/guard_training.py',code)
    for name in ['laptop.py','schedule.json','README.md']:z.write(R/'configurations'/name,name)
    z.write(R.parent/'phase_5a/rtx4050/setup.bat','setup.bat')
with tempfile.TemporaryDirectory(dir=P) as temp:
    root=Path(temp).resolve()
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None and not any(x.startswith('private/') or x.endswith(('.env','.parquet')) for x in z.namelist())
        z.extractall(root)
    for p in files:
        (root/p).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(p,root/p)
    for action in ['check','smoke','collect']:
        subprocess.run([sys.executable,'laptop.py',action],cwd=root,check=True)
    (root/files[0]).write_bytes(b'modified')
    result=subprocess.run([sys.executable,'-c',"from laptop import verify;verify()"],cwd=root,capture_output=True)
    assert result.returncode and b'clearance' in result.stderr
    print('Phase 6 archive passed integrity and rejection checks')

