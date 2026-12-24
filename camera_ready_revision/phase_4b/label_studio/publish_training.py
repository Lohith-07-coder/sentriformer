"""Publish paired AI suggestions only to the designated training project."""
import csv
import time
from collections import Counter
import pyarrow as pa
import pyarrow.parquet as pq
import ai_preannotation as ai
from create_projects import API, TITLES, D, HERE, read, write, check, base

OUT = D / 'training' / 'assisted'
BATCH = 20


def prepare():
    state = read(OUT / 'benchmark.json')
    queue = read(OUT / 'review_queue.json')
    check(len(queue) == len(state['rows']) == 100, 'Incomplete inference')
    results = {}
    for task in queue:
        data = task['data']
        sid = data['sample_id']
        row = state['rows'][int(sid[5:])]
        check(row['split'] == 'train' and row['text'] == data['text'], 'Sample mismatch')
        p = row['roberta']
        label = max(p, key=p.get)
        q = row['qwen']
        margin = p[label] - sorted(p.values())[-2]
        reasons = []
        if label != q['sentiment']:
            reasons.append('disagreement')
        if p[label] < .70 or q['confidence'] < .70:
            reasons.append('low confidence')
        if margin < .15:
            reasons.append('close scores')
        data.update(ai_sentiment=label, ai_score=p[label], qwen_label=q['sentiment'],
                    qwen_score=q['confidence'], review_priority='urgent' if reasons else 'standard',
                    review_reason=', '.join(reasons) or 'validation required')
        results[sid] = (task, dict(**data, **{'p_'+k.lower(): v for k,v in p.items()},
                                   margin=margin, origin='AI', accepted=False, requires_review=True,
                                   cardiff_revision=ai.REV, qwen_digest=state['qwen_digest']))
    check(len(results) == 100, 'Duplicate samples')
    return results


def publish():
    expected = prepare()
    api = API()
    ids = read(D/'projects.json')
    pid = int(ids['training'])
    project = api.call(f'projects/{pid}/')
    check(pid not in (ids['pilot'], ids['main']) and project['title'] == TITLES['training']
          and project['label_config'].strip() == (HERE/'sentiment_interface.xml').read_text(encoding='utf8').strip(),
          'Unexpected training destination')
    def inspect():
        seen = {}
        for task in api.tasks(pid):
            sid = task['data'].get('sample_id')
            check(sid in expected and sid not in seen and task['data'] == expected[sid][0]['data'],
                  'Duplicate, unrelated or changed training task')
            predictions = task['predictions']
            check(len(predictions) >= 2, 'Missing paired predictions')
            for want in expected[sid][0]['predictions']:
                matches = [p for p in predictions if p['model_version'] == want['model_version']]
                check(len(matches) == 1 and abs(matches[0]['score'] - want['score']) < 1e-6
                      and matches[0]['result'] == want['result'], 'Prediction mismatch')
            seen[sid] = task['id']
        return seen

    seen = inspect()
    pending = [task for sid,(task,_) in expected.items() if sid not in seen]
    start = time.monotonic()
    for i in range(0,len(pending),BATCH):
        batch = pending[i:i+BATCH]
        api.call(f'projects/{pid}/import','POST',json=batch)
        seen = inspect()
        check(all(t['data']['sample_id'] in seen for t in batch), 'Missing imported task')
        progress = dict(verified=len(seen), pending=len(expected)-len(seen),
                        eta_seconds=round((time.monotonic()-start)*(len(pending)-i-len(batch))/(i+len(batch))))
        write(OUT/'progress.json', progress)
        print(progress, flush=True)
    check(seen.keys() == expected.keys(), 'Incomplete import')
    rows = [dict(r, task_id=seen[sid], project_id=pid) for sid,(_,r) in expected.items()]
    write(OUT/'predictions.json',rows)
    with (OUT/'predictions.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    pq.write_table(pa.Table.from_pylist(rows), OUT/'predictions.parquet')
    check(pq.read_table(OUT/'predictions.parquet').to_pylist() == read(OUT/'predictions.json') == rows,
          'Export mismatch')
    with (OUT/'predictions.csv').open(encoding='utf-8-sig',newline='') as f:
        check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in rows], 'CSV mismatch')
    report = dict(total=len(expected), processed=len(seen), pending=0, failed=0, eta_seconds=0,
                  review_required=len(rows), accepted=0, predictions=2*len(rows))
    for field in ['ai_sentiment','qwen_label','review_priority','review_reason']:
        report[field] = Counter(r[field] for r in rows)
    for field in ['ai_score','qwen_score']:
        report[field] = Counter('below .70' if r[field]<.70 else '.70 to below .90'
                                if r[field]<.90 else '.90 and up' for r in rows)
    write(OUT/'report.json',report)
    print(base()+f'/projects/{pid}/data', 'new',len(pending),report)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    ai.T = OUT
    ai.run()
    publish()
