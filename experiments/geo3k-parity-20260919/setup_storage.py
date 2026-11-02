from control import *
import importlib.util,sys
base=Path('/home/rebecca/controller/four-experiments-20260905/geo3k-east5-v6e32');sys.path.insert(0,str(base))
s=importlib.util.spec_from_file_location('shared_setup',base/'setup_shared.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.ROOT=str(ROOT)
m.setup(tpu=TPU,zone=ZONE,accelerator='v6e-32')
