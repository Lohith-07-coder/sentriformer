"""Copy to the extracted Phase 6 root. Produce an aggregate-only return."""
from pathlib import Path
import json,hashlib,zipfile
def filehash(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def bundle(root):
    plan=json.loads((root/'schedule.json').read_text())
    observed={k:filehash(root/k) for k in plan['hashes']}
    if observed!=plan['hashes']:raise ValueError('Dataset drift')
    files=['laptop.py','camera_ready_revision/phase_5b/multitask_learning/engine.py','camera_ready_revision/phase_5b/embeddings/core.py','sentriformer/checkpoints/config.json','sentriformer/tokenizer/sentritokenizer_v1/tokenizer.json','sentriformer/wsp_runs/FINAL_T5a/sentriformer_t5a.pt']
    meta=dict(observed=observed,files={k:filehash(root/k) for k in files})
    with zipfile.ZipFile(root/'phase6-return.zip','x',zipfile.ZIP_DEFLATED) as z:
        for f in ['aggregate.json','schedule.json','laptop.py']:z.write(root/f,f)
        z.writestr('verified.json',json.dumps(meta))
if __name__=='__main__':bundle(Path.cwd())

