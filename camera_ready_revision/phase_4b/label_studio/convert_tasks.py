"""Validate the frozen A workbooks and emit only the two blinded columns."""
import csv,re,unicodedata
from openpyxl import load_workbook
from local import SOURCE,D,write,read
def check(b,msg):
    if not b:raise ValueError(msg)
def convert():
    rows=read(SOURCE/'private_mapping.json')
    excluded=read(SOURCE/'excluded_from_training.json')
    check(len(rows)==len(excluded)==600,'Study size changed')
    for field in ('id','sample_id','key','group_id'):
        check(len({r[field] for r in rows})==600,'Overlapping study IDs, text or groups')
    check({tuple(r[k] for k in ('id','group_id','key','stage')) for r in excluded}==
          {tuple(r[k] for k in ('id','group_id','key','stage')) for r in rows},'Exclusion list differs')
    normalized=set()
    for stage,prefix,n in [('pilot','pilot_annotator_A',50),('main','sentiment_annotator_A',500),('development','development_only',50)]:
        expected={r['sample_id']:r['text'] for r in rows if r['stage']==stage}
        with (SOURCE/(prefix+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            data=list(csv.reader(f))
        try:wb=load_workbook(SOURCE/(prefix+'.xlsx'),read_only=True)
        except PermissionError:
            print(stage,'workbook locked, checking CSV against immutable mapping')
            wb=None
        xls=[list(r[:7]) for r in wb.active.values] if wb else data
        if wb:wb.close()
        check(xls[0]==data[0]==['sample_id','redacted_text','human_label','confidence','ambiguous','comments','completion'],'Unexpected columns')
        check(len(data)==len(xls)==n+1 and len(expected)==n,'Count mismatch')
        tasks=[]
        for row,x in zip(data[1:],xls[1:],strict=True):
            sid,t=row[:2]
            check(x[:2]==row[:2] and expected.pop(sid,None)==t and re.fullmatch('S[A-F0-9]{14}',sid),'Unexpected ID or changed text')
            key=' '.join(unicodedata.normalize('NFKC',t).lower().split())
            check(key and key not in normalized,'Empty or duplicate text')
            normalized.add(key)
            check(not re.search(r'\d|@|https?://|www\.|[<>]|(?:my name is|my address is|my email is)\s+(?!\[)',t,re.I),'Potential identifier. Review privately before import.')
            tasks.append({'data':{'sample_id':sid,'text':t}})
        if stage!='development':
            dst=D/stage/'tasks.json'
            if dst.exists():check(read(dst)==tasks,'Frozen tasks changed. Refusing overwrite.')
            else:write(dst,tasks)
            check(read(dst)==tasks,'JSON round trip failed')
        print(stage,n,'verified', 'excluded' if stage=='development' else 'blind tasks')
if __name__=='__main__':convert()
