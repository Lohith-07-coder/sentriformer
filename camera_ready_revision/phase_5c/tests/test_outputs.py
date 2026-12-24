"""Read-only invariants over measured outputs and repository links."""
from pathlib import Path
import json,re,numpy as np
R=Path(__file__).resolve().parents[1]
def read(name):return json.loads((R/'results'/(name+'.json')).read_text())
f=read('comparisons')
assert len(f['ranks'])==5 and all(x[0]=='E3' for x in f['ranks'])
assert len(f['holm_mcnemar'])==27
assert sum(read('sensitivity')['stars'])==792
assert len(read('cv'))==60 and len(read('minilm'))==63
assert read('qwen')['routing']['represented']==14
assert read('paper_audit')['checks']['references']==24
for name in ['fp32_cpu','fp32_gpu','int8_cpu','fp16_gpu','onnx_cpu']:
    r=read(name)
    for n,table in r['latency'].items():
        for op,m in table.items():
            assert 0<m['median_ms']<=m['p95_ms']<=m['p99_ms']
            assert np.isclose(m['rows_second'],1000*int(n)/m['mean_ms'])
for p in [*R.rglob('*.md'),Path('REVIEWER_RESPONSES.md'),Path('README.md')]:
    for link in re.findall(r'\]\(([^)]+)\)',p.read_text(encoding='utf-8-sig')):
        if not link.startswith(('http','#','mailto:')):
            assert (p.parent/link.split('#')[0]).exists(),(p.name,link)
print('PASS metrics, timing, citations and local documentation links')

