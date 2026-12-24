"""Freeze a stratified private sample once. Never regenerate over returned ratings."""
from pathlib import Path
import csv,json,random,hashlib,collections,math,shutil,re
import pyarrow.parquet as pq
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.formatting.rule import FormulaRule
from openpyxl.utils import get_column_letter
from rapidfuzz import fuzz
P=Path(__file__).parent
D=Path('private/human_annotation/sentiment')
F=Path('private/phase4')
LABELS=['Positive','Negative','Neutral','Ambiguous / needs review','Unusable / insufficient context']
CONF=['High','Medium','Low']
HEAD=['sample_id','redacted_text','human_label','confidence','ambiguous','comments','completion']
def safe(text):
    return "'"+text if text.lstrip().startswith(('=','+','-','@','\t','\r')) else text
def book(path,rows):
    w=Workbook();s=w.active;s.title='Ratings';s.freeze_panes='C2';s.sheet_view.showGridLines=False
    s.append(HEAD);n=len(rows)+1
    for i,r in enumerate(rows,2):
        s.append([r['sample_id'],safe(r['text']),None,None,None,None,f'=IF(COUNTA(C{i}:E{i})=3,"Complete","Open")'])
        s.row_dimensions[i].height=min(405,34+15*math.ceil(len(r['text'])/65))
        for cell in s[i]:
            cell.alignment=Alignment(vertical='top',wrap_text=True)
            cell.fill=PatternFill('solid',fgColor=('EAF3F6' if i%2 else 'F7FAFC') if cell.column not in (3,4,5,6) else 'FFF5D8')
    for j,width in enumerate([20,78,35,17,17,36,17,3,21,13],1):s.column_dimensions[get_column_letter(j)].width=width
    for col,options in zip('CDE',[LABELS,CONF,['Yes','No']]):
        dv=DataValidation(type='list',formula1='"'+','.join(options)+'"',allow_blank=True,showErrorMessage=True,showDropDown=False)
        dv.errorTitle='Invalid selection';dv.error='Choose an item from the list.';dv.errorStyle='stop'
        s.add_data_validation(dv);dv.add(f'{col}2:{col}{n}')
    s['I1']='Progress';s['J1']='Records';s['I2']='Complete';s['J2']=f'=COUNTIF(G2:G{n},"Complete")'
    s['I3']='Missing labels';s['J3']=f'=COUNTBLANK(C2:C{n})';s['I4']='Total';s['J4']=n-1
    s.auto_filter.ref=f'A1:G{n}';s.row_dimensions[1].height=28
    for c in s[1]:
        c.font=Font(color='FFFFFF',bold=True);c.fill=PatternFill('solid',fgColor='123955')
    for status,color in [('Complete','C3EEDC'),('Open','FFDFD5')]:
        s.conditional_formatting.add(f'G2:G{n}',FormulaRule(formula=[f'$G2="{status}"'],fill=PatternFill('solid',fgColor=color)))
    w.save(path)
    x=load_workbook(path);sheet=x.active
    assert sheet.max_row==n and len(sheet.data_validations.dataValidation)==3
    assert all(sheet.cell(i,2).data_type=='s' for i in range(2,n+1))
    x.close()
    with path.with_suffix('.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(HEAD)
        for r in rows:writer.writerow([r['sample_id'],safe(r['text']),'','','','',''])
def allocate(groups,n):
    # Each represented stratum gets at least one slot. Use square-root allocation.
    counts={k:1 for k in groups}
    while sum(counts.values())<n:
        k=max((k for k in counts if counts[k]<len(groups[k])),key=lambda k:math.sqrt(len(groups[k]))/(counts[k]+1))
        counts[k]+=1
    return counts
def main():
    if D.exists() and any(D.glob('*.xlsx')):raise FileExistsError('Frozen package exists')
    D.mkdir(parents=True,exist_ok=True)
    rng=random.Random(4862026)
    groups=collections.defaultdict(list)
    for r in pq.read_table(F/'frame.parquet').to_pylist():
        groups[r['stratum']].append(r)
    # Pool tiny strata within source. One draw per phase must remain possible.
    for k in list(groups):
        if len(groups[k])<12:
            a=groups.pop(k)
            dest=max((g for g in groups if groups[g][0]['source']==a[0]['source']),key=lambda g:len(groups[g]))
            groups[dest].extend(a)
    counts={k:len(v) for k,v in groups.items()}
    manifest=dict(seed=4862026,frame=json.loads((F/'population.json').read_text()),split='test',population=counts,
        design='One randomized order per stratum after exclusions. Disjoint main, pilot and development draws. Marginal inclusion n_h/N_h. Weights target the eligible frame only.',
        checkpoint_exposure='Unknown for historical pretraining and supervised data. Reconstructed train/val exact normalized input and response overlap screened.',
        exclusions='No generated Bitext, later turns, repeated groups, unusable masked texts or exact normalized train/validation matches. See sample_frame.py.',
        allocations={})
    for pool in groups.values():rng.shuffle(pool)
    results={}
    for stage,n in [('main',500),('pilot',50),('development',50)]:
        alloc=allocate(groups,n);manifest['allocations'][stage]=alloc
        rows=[]
        for g,m in alloc.items():
            for _ in range(m):
                r=groups[g].pop()
                r.update(sample_id='S'+rng.randbytes(7).hex().upper(),stage=stage,stratum=g,probability=m/counts[g],weight=counts[g]/m,original_sentiment=None,teacher_prediction=None,model_prediction=None)
                rows.append(r)
        results[stage]=rows
        print(stage,collections.Counter(x['source'] for x in rows),len(set(x['category'] for x in rows)))
    allrows=sum(results.values(),[])
    assert len({r['group_id'] for r in allrows})==len({r['sample_id'] for r in allrows})==len({r['id'] for r in allrows})==600
    for i,r in enumerate(allrows):
        assert not re.search(r'\d|@|https?://|www\.',r['text'],re.I)
        assert not any(fuzz.ratio(r['text'].lower(),x['text'].lower(),score_cutoff=96) for x in allrows[:i]),'Review duplicate frame'
    for stage,prefix in [('pilot','pilot'),('main','sentiment')]:
        for who in 'ABC':
            rows=results[stage].copy();rng.shuffle(rows)
            book(D/f'{prefix}_annotator_{who}.xlsx',rows)
    book(D/'adjudication_template.xlsx',results['main'])
    book(D/'development_only.xlsx',results['development'])
    (D/'private_mapping.json').write_text(json.dumps(allrows,ensure_ascii=False),encoding='utf8')
    (D/'sampling_manifest.json').write_text(json.dumps(manifest,indent=2))
    (D/'excluded_from_training.json').write_text(json.dumps([{k:r[k] for k in ('id','group_id','key','stage')} for r in allrows]))
    shutil.copyfile(P/'annotation_guidelines.md',D/'annotation_guidelines.md')
if __name__=='__main__':main()
