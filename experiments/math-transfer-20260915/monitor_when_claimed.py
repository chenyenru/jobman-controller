import time
from pathlib import Path
R=Path(__file__).parent
while not (R/'.claim.json').exists():time.sleep(30)
from monitor import main
main('qwen')
