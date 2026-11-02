import ast,hashlib,types
from pathlib import Path
from tunix.sft import peft_trainer
s=Path(__file__).with_name('run_train.py').read_text();f=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='install_model_donation')
class Trainer(peft_trainer.PeftTrainer):pass
env=dict(hashlib=hashlib,peft_trainer=peft_trainer,train_sft=types.SimpleNamespace(MaxTextPeftTrainer=Trainer))
exec(compile(ast.Module(body=[f],type_ignores=[]),'donation-test','exec'),env);env['install_model_donation']()
assert Trainer.jit_train_and_eval_step is not peft_trainer.PeftTrainer.jit_train_and_eval_step
assert ('model','optimizer','grad_accumulator') in Trainer.jit_train_and_eval_step.__code__.co_consts
print('PASS: guarded patch installs on exact pinned trainer and donates model/optimizer/accumulator')
