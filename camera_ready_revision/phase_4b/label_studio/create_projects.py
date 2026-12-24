"""Session-authenticated REST client. Never sends records to an external host."""
from local import D,HERE,base,config,read,write
from convert_tasks import convert,check
import requests
TITLES={'pilot':'SentriFormer - Pilot Sentiment Annotation','main':'SentriFormer - Human Sentiment Evaluation','training':'SentriFormer - AI Assisted Training Annotation','repeat':'SentriFormer - Blinded Repeat Sentiment'}
class API:
    def __init__(self):
        s=self.session=requests.Session()
        s.trust_env=False
        url=base()+'/user/login/'
        r=s.get(url,timeout=60,allow_redirects=False)
        check(r.status_code==200 and 'csrfmiddlewaretoken' in r.text and 'Label Studio' in r.text,'Check local server')
        cfg=config()
        s.headers.update({'Referer':url})
        response=s.post(url,data={'email':cfg['LABEL_STUDIO_USERNAME'],'password':cfg['LABEL_STUDIO_PASSWORD'],'csrfmiddlewaretoken':s.cookies['csrftoken']},allow_redirects=False,timeout=60)
        check(response.status_code in (302,303),'Local sign-in failed. Check private login configuration.')
        s.headers.update({'X-CSRFToken':s.cookies['csrftoken']})
    def call(self,path,method='GET',**kwargs):
        r=self.session.request(method,base()+'/api/'+path,allow_redirects=False,timeout=120,**kwargs)
        if not 200<=r.status_code<300:
            raise RuntimeError(f'Local {method} {path.split("?")[0]} returned {r.status_code}. Check server and configuration.')
        return r.json() if r.content else None
    def all(self,path):
        records=[]
        for page in range(1,1001):
            data=self.call(path+('&' if '?' in path else '?')+f'page_size=100&page={page}')
            if isinstance(data,list):return data
            batch=data.get('results',data.get('tasks',[]))
            records.extend(batch)
            if not batch or len(records)>=data.get('count',data.get('total',len(records))):return records
        raise ValueError('Pagination did not terminate')
    def tasks(self,pid):
        return self.all(f'tasks/?project={int(pid)}&fields=all')
    def ensure(self,stage,title,entries):
        projects=[p for p in self.all('projects/') if p['title']==title]
        check(len(projects)<=1,'Multiple matching projects. Resolve manually.')
        xml=(HERE/'sentiment_interface.xml').read_text(encoding='utf8')
        desc={'reduced':'Exploratory blind study. Rate once here only. Leave the original main study untouched.','audit':'Independent training quality review. No model suggestions.','difficult':'Separate training review only. Do not submit duplicates in Project 3.','pilot':'Blind pilot. Label all 50 independently before the main study.','main':'Blind single-rater evaluation. Keep judgments independent of model output.','training':'Training only. AI suggestions require review and independent validation.','repeat':'Blind consistency check. Do not consult the first round.'}.get(stage,'Synthetic integration check')
        if not projects:
            project=self.call('projects/','POST',json={'title':title,'description':desc,'label_config':xml,'show_collab_predictions':False,'show_skip_button':True})
        else:project=self.call(f"projects/{projects[0]['id']}/")
        pid=project['id']
        check(project['label_config'].strip()==xml.strip(),'Interface drift. Review before importing.')
        if stage == 'training':
            check(title == TITLES['training'] and not entries, 'Use the separate training publisher')
            print(stage,pid,'preserved',base()+f'/projects/{pid}/data')
            return pid
        check(not project.get('show_collab_predictions'),'Disable prediction display first')
        expected={r['data']['sample_id']:r['data'] for r in entries}
        check(len(expected)==len(entries),'Duplicate source IDs')
        def verify():
            seen=set()
            for t in self.tasks(pid):
                data=t['data'];sid=data.get('sample_id')
                check(sid not in seen and expected.get(sid)==data and not t.get('predictions') and not t.get('total_predictions'),'Unexpected task, duplicate or prediction')
                seen.add(sid)
            return seen
        seen=verify()
        pending=[r for r in entries if r['data']['sample_id'] not in seen]
        if pending:self.call(f'projects/{pid}/import','POST',json=pending)
        check(verify()==set(expected),'Import did not reconcile')
        print(stage,pid,len(entries),'new',len(pending),base()+f'/projects/{pid}/data')
        return pid
def main():
    convert()
    api=API()
    ids={}
    for k in ['pilot','main','training']:
        ids[k]=api.ensure(k,TITLES[k],read(D/k/'tasks.json') if k!='training' else [])
    write(D/'projects.json',ids)
if __name__=='__main__':main()
