from pathlib import Path
import os,subprocess,json,re,pymupdf as pdf
root=Path('camera_ready_revision/phase_4')
d=root/'manuscript'
p=d/'main.tex'
s=p.read_text(encoding='utf8')
s=s.replace('Everything ran on one NVIDIA RTX~3060','The historical runs used one NVIDIA RTX~3060').replace('The reconstructed corpus contains','The RTX~3050 revision used a reconstructed corpus of').replace('a reconstructed corpus of 3,533,185 rows versus 3,538,711 historically.', '3,533,185 reconstructed rows versus 3,538,711 historically.')
s=s.replace('30\\,ms (classification)','30\\,ms (heads plus one token)').replace('all classification heads together take','classification plus one generated token took')
s=s.replace('At batch size one the CPU is faster than the GPU (59\\,ms and 586\\,ms), because kernel-launch overhead dominates a model this small.', 'For this batch-one workload the CPU had lower medians than the RTX~3060 (59\\,ms and 586\\,ms).')
s=s.replace('the action-word rate was unchanged (39.6\\% $\\rightarrow$ 40.2\\%).','the action-word change was inconclusive (39.6\\% to 40.2\\%, CI $-2.4$ to $+3.6$ points).')
s=s.replace('generic phrasing fell from 25.8','generic phrasing versus T4d fell from 25.8').replace('broken-link replies fell from 5.8','broken-link replies versus T4d fell from 5.8')
s=s.replace('The classification heads moved by less than one point on validation','The reported classification metrics changed by less than one percentage point versus SF-Ctx on validation')
s=s.replace('on the sealed test split exactly once','under the historical sealed-test protocol')
p.write_text(s,encoding='utf8')
p=d/'tables/tab_test.tex'
p.write_text(p.read_text(encoding='utf8').replace('Each checkpoint was scored on the test split exactly once, after selection on validation data.', 'Historical checkpoints selected using validation data.'),encoding='utf8')
fc=Path('private/phase5c/fonts.conf')
fc.write_text('<fontconfig><dir>C:/Windows/Fonts</dir><cachedir>'+str(fc.parent.resolve().as_posix())+'/fontcache</cachedir></fontconfig>')
with (fc.parent/'compile.log').open('w') as log:
    subprocess.run([str(Path('private/phase4/tex/tectonic.exe').resolve()),'--untrusted','--keep-logs',str(d/'main.tex')],env={**os.environ,'FONTCONFIG_FILE':str(fc.resolve())},stdout=log,stderr=log,check=True)
doc=pdf.open(d/'main.pdf')
text='\n'.join(p.get_text() for p in doc)
log=(d/'main.log').read_text(encoding='utf8')
report=dict(pages=len(doc),references=len(set(re.findall(r'(?m)^\[(\d+)\]',text))),unresolved_markers=text.count('??'),overflow_boxes=log.count('Overfull'),underfull_boxes=log.count('Underfull'),font_substitution_warnings=log.count('LaTeX Font Warning:'),undefined_references=log.count('undefined references'),outside_page_blocks=sum(b[3]>page.rect.height for page in doc for b in page.get_text('blocks')),appendix_pages=[page.number+1 for page in doc if 'Table IX' in page.get_text() or 'TABLE IX' in page.get_text()])
print(report)
assert report['pages']==8 and report['references']==24 and not report['undefined_references'] and not report['overflow_boxes']
(root/'manuscript_checks.json').write_text(json.dumps(report,indent=2))


