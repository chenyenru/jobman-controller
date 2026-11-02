import json
from pathlib import Path
P=Path(__file__).parent;S=P.parent/'maxtext-cc79eb8b0172849875f9dd767946113dc9c40d28'
for relative,text in json.loads((P/'recipe-files.json').read_text()).items():
 p=S/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(text)
