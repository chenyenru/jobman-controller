import json,sys,statistics as st,collections
sys.path.insert(0,'/home/rebecca/gemma4-eval-minishards-20260919')
from loop_metrics import exact_loop,ngram_repeat_rate,tail_compression,first_stated_match,outcome
from math_verify import parse,verify,LatexExtractionConfig,ExprExtractionConfig
S='/tmp/claude-1006/-home-rebecca/383f339e-67c0-4ef7-81d9-55d524501b7a/scratchpad/'
rows=json.load(open(S+'shards/all_rows.json')); rb=json.load(open(S+'shards/base_rescore.json'))
BOUND=(1,105,106)
def boxed_all(t):
    out=[];i=0
    while True:
        j=t.find('\\boxed{',i)
        if j<0: return out
        k=j+7;d=1
        while k<len(t) and d:
            d+= (t[k]=='{')-(t[k]=='}'); k+=1
        if d==0: out.append((j,t[j+7:k-1]))
        i=j+7
def ext(x): return parse(x,extraction_config=[LatexExtractionConfig(),ExprExtractionConfig()],fallback_mode='no_fallback',extraction_mode='first_match')
def math_reached(text,ref):
    g=ext('$\\boxed{'+ref+'}$'); seen={}
    for pos,b in boxed_all(text):
        if b in seen: continue
        try: ok=bool(verify(g,ext('$\\boxed{'+b+'}$')))
        except Exception: ok=False
        seen[b]=ok
        if ok: return pos
    return None
out=[]
def add(run,ds,i,ids,text,correct,finish,ref,question=''):
    lp=exact_loop(ids)
    truncated=finish=='length'
    gold=ref.split('####')[-1].strip() if ds=='gsm8k' else ref
    pos=first_stated_match(text,gold,question) if ds=='gsm8k' else math_reached(text,ref)
    out.append(dict(run=run,dataset=ds,index=i,tokens=len(ids),truncated=truncated,correct=correct,**lp,
        ngram_repeat=round(ngram_repeat_rate(ids),4),tail_compression=round(tail_compression(ids),4),
        reached_char=pos,reached_frac=(round(pos/max(1,len(text)),3) if pos is not None else None),
        outcome=outcome(correct,lp['looped'],pos,truncated)))
for k,r in rows.items():
    s,ds,i=k.split('|'); i=int(i)
    ids=r['completion_token_ids']; text=r['generated_text']; correct=r['correct']; finish=r['finish_reason']
    if s=='0':
        b=rb[k]; correct=b['rescored_correct']
        if b['trimmed_at_token'] is not None:
            end=next(j for j,x in enumerate(ids) if x in BOUND); ids=ids[:end]; text=b['rescored_text']; finish='stop'
    add({'0':'base','80':'syn80','160':'syn160','233':'syn233'}[s],ds,i,ids,text,correct,finish,r['reference'],r['question'])
H='/home/rebecca/gemma4-26b-gsm8k-20260911/corrected-artifacts-20260921-v2/'
for m,run in [('sft','human233'),('base','base_vllm')]:
    for l in open(H+f'{m}/corrected-turn-boundary-v2/corrected-generations.jsonl'):
        r=json.loads(l); ids=r['completion_token_ids']
        fin='length' if (not r['boundary_applied'] and len(ids)>=1024) else 'stop'
        add(run,'gsm8k',int(r['index']),ids,r['generated_text'],r['correct'],fin,r['reference'],r['question'])
json.dump(out,open(S+'loop_metrics_rows.json','w'))
summ={}
for key in sorted({(o['run'],o['dataset']) for o in out}):
    R=[o for o in out if (o['run'],o['dataset'])==key]; n=len(R); L=[o for o in R if o['looped']]
    oc=collections.Counter(o['outcome'] for o in R)
    summ['/'.join(key)]=dict(n=n,correct=oc['correct'],truncated=sum(o['truncated'] for o in R),looped=len(L),
        looped_among_truncated=sum(o['looped'] for o in R if o['truncated']),looped_not_truncated=sum(o['looped'] and not o['truncated'] for o in R),
        median_onset=(st.median(o['onset'] for o in L) if L else None),median_period=(st.median(o['period'] for o in L) if L else None),
        reached_then_lost=oc['reached_then_lost'],loop_never_reached=oc['loop_or_limit_never_reached'],wrong_never_reached=oc['wrong_never_reached'],
        median_ngram_repeat=round(st.median(o['ngram_repeat'] for o in R),3),
        high_ngram_not_exact=sum(o['ngram_repeat']>0.5 and not o['looped'] for o in R))
json.dump(summ,open(S+'loop_metrics_summary.json','w'),indent=1)
for k,v in summ.items(): print(k,v)
