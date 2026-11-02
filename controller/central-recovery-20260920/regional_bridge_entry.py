import runpy,sys,json,time
from pathlib import Path
root=Path(sys.argv[1])
try:runpy.run_path(str(Path(__file__).with_name('gemma_regional_bridge.py')),run_name='__main__')
except Exception as exc:
 p=root/'regional-publication-status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'phase':'FAILED','at':time.time(),'reason':str(exc)[-1200:]}));t.replace(p);raise
