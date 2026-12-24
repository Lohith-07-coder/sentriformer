"""Only the project's loopback instance is allowed. No secrets in CLI arguments."""
from pathlib import Path
import json,os,secrets,socket,sys,time,subprocess,webbrowser
import requests
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
D=ROOT/'private/label_studio'
SOURCE=ROOT/'private/human_annotation/sentiment'
for folder in ('database','logs','exports','pilot','main','training','repeat'):
    (D/folder).mkdir(exist_ok=True,parents=True)
CONFIG=D/'.env'
def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    tmp.replace(path)
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def config():
    return dict(line.split('=',1) for line in CONFIG.read_text().splitlines() if '=' in line)
def base():
    return 'http://localhost:'+str(int(config()['PORT']))
def launch():
    if not CONFIG.exists():
        if any((D/'database').glob('*.sqlite*')):raise RuntimeError('Existing database found. Restore its private .env first.')
        for port in range(8080,8180):
            with socket.socket() as sock:
                try:sock.bind(('127.0.0.1',port))
                except OSError:continue
                break
        else:raise RuntimeError('No available port')
        with CONFIG.open('x') as f:
            f.write(f'PORT={port}\nLABEL_STUDIO_USERNAME=local-{secrets.token_hex(6)}@example.org\nLABEL_STUDIO_PASSWORD={secrets.token_urlsafe(24)}\n')
    cfg=config()
    s=requests.Session();s.trust_env=False
    def ready():
        try:
            r=s.get(base()+'/user/login/',timeout=60,allow_redirects=False)
            if r.status_code==200 and 'csrfmiddlewaretoken' in r.text and 'Label Studio' in r.text:return True
            raise RuntimeError('Unexpected listener on the configured local port')
        except (requests.ConnectionError,requests.Timeout):return False
    if not ready():
        env={**os.environ,**cfg,'DEBUG':'false','LABEL_STUDIO_DEBUG':'false','LABEL_STUDIO_DISABLE_SIGNUP_WITHOUT_LINK':'true','LABEL_STUDIO_COLLECT_ANALYTICS':'false','COLLECT_ANALYTICS':'false','LABEL_STUDIO_DISABLE_TELEMETRY':'true','LABEL_STUDIO_SENTRY_DSN':'','LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED':'false','LABEL_STUDIO_BASE_DATA_DIR':str(D/'database'),'PYTHONUTF8':'1','LABEL_STUDIO_HOST':'','LABEL_STUDIO_ML_BACKEND_V2':'false'}
        with (D/'logs/server.log').open('ab') as log:
            proc=subprocess.Popen([str(Path(sys.executable).with_name('label-studio.exe')),'start','--no-browser','--internal-host','127.0.0.1','--port',cfg['PORT'],'--data-dir',str(D/'database')],cwd=D,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=log,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            (D/'server.pid').write_text(str(proc.pid))
        for _ in range(240):
            if proc.poll() is not None:raise RuntimeError('Server exited. Inspect private logs/server.log locally.')
            if ready():break
            time.sleep(2)
        else:raise TimeoutError('Server is still starting. Retry the launcher.')
    print('Local Label Studio:',base())
    if '--no-browser' not in sys.argv:webbrowser.open(base())
if __name__=='__main__':launch()
