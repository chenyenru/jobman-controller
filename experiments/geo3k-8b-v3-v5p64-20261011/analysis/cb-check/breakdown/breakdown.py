"""CPU: per-admission-group agreement and answer accuracy, grouped vs CB (cb-check seed-1 token dumps).
Rows per host: 384 = 48 prompts x 8 (bench_cb_check.py order: train-order-240.json[rank*48+local], row = local*8+gen).
CB admission groups: 16 consecutive rows (group = row // 16); groups 0-7 fill the fresh 128-slot pool, 8-23 reuse slots.
usage: breakdown.py <dir with tokens-rank*.json> <out.json>"""
import json,sys
from pathlib import Path
import numpy as np
R=Path('/home/rebecca/geo3k-8b-v3-v5p64-20261011')
from qwen3vl.grpo import data
from qwen3vl.grpo import config as config_lib
from qwen3vl.reward_fn import geo3k
from qwen3vl.utils import load_processor
CONFIG=config_lib.load_config(['--config',str(R/'config-train.yaml'),'--set','logging.wandb_enabled=false'])
tok=load_processor(CONFIG.model_id).tokenizer
ds=data._load_hf_dataset(CONFIG.dataset_id,'train')
order=json.loads(Path('/home/rebecca/geo3k-8b-v5p64-20261009/train-order-240.json').read_text())
rows=[]
for rank in range(8):
    d=json.load(open(Path(sys.argv[1])/f'tokens-rank{rank}.json'))
    for r,(a,b) in enumerate(zip(d['grouped'],d['continuous'])):
        label=data.PrepareGeo3K().map(dict(ds[order[rank*48+r//8]]))['label'][0]
        n=min(len(a),len(b));eq=np.asarray(a[:n])==np.asarray(b[:n])
        div=int(np.argmin(eq)) if not eq.all() else n
        ta=tok.decode(a,skip_special_tokens=True);tb=tok.decode(b,skip_special_tokens=True)
        rows.append(dict(rank=rank,row=r,group=r//16,len_g=len(a),len_c=len(b),identical=bool(len(a)==len(b) and eq.all()),first_div=div,
                         correct_g=float(geo3k.answer_reward(ta,label)),correct_c=float(geo3k.answer_reward(tb,label))))
def summ(sel,name):
    s=[x for x in rows if sel(x)]
    if not s:return
    ident=np.mean([x['identical'] for x in s]);fd=np.median([x['first_div'] for x in s if not x['identical']] or [0])
    cg=np.mean([x['correct_g'] for x in s]);cc=np.mean([x['correct_c'] for x in s])
    print(f'{name:34s} n={len(s):5d} identical={ident:.3f} first_div_median={fd:7.1f} acc grouped={cg:.4f} CB={cc:.4f} diff={cc-cg:+.4f}')
    return dict(n=len(s),identical=ident,first_div_median=fd,acc_grouped=cg,acc_cb=cc)
out={}
out['all']=summ(lambda x:True,'all')
out['fresh groups 0-7']=summ(lambda x:x['group']<8,'fresh slots (groups 0-7)')
out['reused groups 8-23']=summ(lambda x:x['group']>=8,'reused slots (groups 8-23)')
for lo,hi in ((8,12),(12,16),(16,20),(20,24)):
    out[f'groups {lo}-{hi-1}']=summ(lambda x,lo=lo,hi=hi:lo<=x['group']<hi,f'groups {lo}-{hi-1}')
out['long rows (CB len>=3000)']=summ(lambda x:x['len_c']>=3000,'long rows (CB len >= 3000)')
out['late long rows']=summ(lambda x:x['len_c']>=3000 and x['group']>=16,'long rows in groups 16-23')
# paired accuracy difference SE
d=np.array([x['correct_c']-x['correct_g'] for x in rows]);print('paired acc diff %.4f +- %.4f (SE)'%(d.mean(),d.std(ddof=1)/np.sqrt(len(d))))
out['paired_acc_diff']=[float(d.mean()),float(d.std(ddof=1)/np.sqrt(len(d)))]
json.dump(dict(summary=out,rows=rows),open(sys.argv[2],'w'))
