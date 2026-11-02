import pandas as pd, numpy as np
def load(rid):
    h=pd.read_csv(f'wbruns/{rid}.csv'); return h.dropna(subset=['optimizer_step','accepted_reward_mean']).groupby('optimizer_step').last()
clean=load('2g57pag5'); b=load('qwen3-deepscaler-v6e-32-60ec3b8b'); c=load('qwen3-deepscaler-v6e-32-89e2ec31'); d=load('qwen3-deepscaler-v6e-32-a9992af4')
M=['accepted_reward_mean','response_tokens','attempted_groups','gradient_norm','parameter_delta_norm','loss','mean_absolute_logprob_difference','first_token_max_difference','max_behavior_actor_logprob_difference']
for (x,y,s) in [(clean,b,35),(b,c,40),(c,d,60)]:
    assert np.allclose(x.loc[s,M].astype(float),y.loc[s,M].astype(float)),s
parts=[clean.loc[2:35].assign(source_run='2g57pag5 (consolidated)'),b.loc[36:40].assign(source_run='60ec3b8b'),c.loc[41:60].assign(source_run='89e2ec31'),d.loc[61:62].assign(source_run='a9992af4')]
t=pd.concat(parts)[M+['source_run']]; t.index.name='optimizer_step'
t['mean_response_tokens']=t['response_tokens']/128
t.to_csv('deepscaler_grpo_trajectory_steps2-62.csv')
print(len(t), t.index.min(), t.index.max(), 'missing', sorted(set(range(2,63))-set(t.index)))
def blk(a,b_):
    x=t.loc[a:b_]; return f"{a}-{b_}: reward {x.accepted_reward_mean.mean():.3f}, len {x.mean_response_tokens.mean():.0f}, groups {x.attempted_groups.mean():.1f}, gnorm {x.gradient_norm.mean():.3f}, dparam {x.parameter_delta_norm.mean():.4f}, |dlogp| {x.mean_absolute_logprob_difference.mean():.4f}"
for a,b_ in [(2,11),(12,21),(22,31),(32,41),(42,51),(52,62)]: print(blk(a,b_))
x=np.array(t.index,float)
for col in ['accepted_reward_mean','mean_response_tokens','attempted_groups']:
    print(col,'slope/10 steps',round(10*np.polyfit(x,t[col],1)[0],4),'r',round(np.corrcoef(x,t[col])[0,1],3))
