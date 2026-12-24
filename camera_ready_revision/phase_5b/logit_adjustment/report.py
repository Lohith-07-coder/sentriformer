import json
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def load(name):return json.loads((R/'results'/(name+'.json')).read_text())
a=load('statistics')
header='| Method | Accuracy | Macro F1 | SD | Balanced | Two P | Two R | Two F1 | MAE | QWK |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
rows=[header]
for name,m in a['stats'].items():
    vals=[m[k]['mean'] for k in ['accuracy','macro_f1','balanced','two_precision','two_recall','two_f1','mae','qwk']]
    vals.insert(2,m['macro_f1']['sd'])
    rows.append('| '+name+' | '+' | '.join('—' if x is None else f'{x:.4f}' for x in vals)+' |')
(R/'logit_adjustment/README.md').write_text("""# Validation sensitivity

The [selection rule](../configurations/selection.json) uses mean validation macro F1. SD measures variability across three head seeds. The deployed E0 reference was evaluated once. E2 subtracts tau times the natural logarithm of training priors from E1 logits. Zero adjustment exactly matched E1. No prior adjustment was applied to E0 or weighted heads. The historical trainer used inverse square-root weights and random subset sampling. Further prior correction could amplify rare-class predictions twice.

"""+'\n'.join(rows)+"""

For accuracy, macro F1 and two-star recall jointly, all grid points except 0.90 are nondominated. At 0.85 recall matches 0.90 while accuracy and macro F1 are higher. The apparent optimum is unstable. Across 2,000 rating-stratified validation bootstrap resamples, 0.80 won 655 times and 0.75 won 412 times. Re-selecting within each bootstrap describes instability, without creating a fresh evaluation set. The [full statistics](../results/statistics.json) include paired differences, per-class dispersion and exact intervals. Selection on the same data makes the intervals exploratory.
""",encoding='utf8')
pairs=load('gradients')['summary']
lines=['# Gradient conflict frequency','', 'Negative cosines out of 24 matched draws. The shared block includes token embeddings and final normalization.','', '| Tasks | All | Embedding | Layer 1 | Layer 2 | Layer 3 | Layer 4 | Mean cosine |','|---|---:|---:|---:|---:|---:|---:|---:|']
for pair,v in pairs['shared'].items():
    lines.append('| '+pair+' | '+' | '.join(str(x[pair]['negative']) for x in pairs.values())+' | '+format(v['mean'],'.5f')+' |')
(R/'gradient_analysis/README.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
smoke=load('smoke')
timings=dict(extraction=sum(json.loads(p.read_text())['seconds'] for p in (R/'results').glob('*cache.json')),teacher=load('teacher_probe')['seconds'],heads_and_E0=sum(r['seconds'] for r in load('csat') if not r['arm'].startswith('E2')),gradients=load('gradients')['seconds'],smoke=sum(v['seconds'] for v in smoke),recovery=load('recovery')['seconds'],clean_archive_smoke=3.0170626000035554)
cost=dict(timed_seconds=timings,total_hours=sum(timings.values())/3600,estimated_sentri_hours=sum(v['seconds'] for v in smoke)*3*10000/6/3600)
(R/'results/timing.json').write_text(json.dumps(cost,indent=2))
print(cost)

