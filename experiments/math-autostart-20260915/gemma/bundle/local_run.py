import json
from pathlib import Path
class LocalRun:
 def __init__(self):
  x=json.loads(Path('/home/rebecca/math-autostart-20260915/gemma/worker/logging.json').read_text());self.url=x['url'];self.id=x['id'];self.project='math-transfer';self.summary={}
 def log(self,x):pass
 def finish(self):pass
