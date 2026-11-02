import pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
t=pd.read_csv('deepscaler_grpo_trajectory_steps2-62.csv',index_col=0)
C='#2a78d6'; INK='#0b0b0b'; INK2='#52514e'; GRID='#e4e3df'; BG='#fcfcfb'
panels=[('accepted_reward_mean','Reward in accepted groups','fraction correct, 8 mixed groups × 16'),
        ('mean_response_tokens','Mean response length','tokens per completion (cap 8,192)'),
        ('attempted_groups','Groups sampled to fill batch','to find 8 groups with 1–15 correct'),
        ('gradient_norm','Gradient norm','per optimizer step')]
fig,axs=plt.subplots(2,2,figsize=(12,7.2),facecolor=BG)
for ax,(col,title,sub) in zip(axs.flat,panels):
    y=t[col]; ax.set_facecolor(BG)
    ax.plot(y.index,y,color=C,alpha=.35,lw=1.2,marker='o',ms=3.5)
    ax.plot(y.index,y.rolling(5,center=True,min_periods=3).mean(),color=C,lw=2.2)
    ax.set_title(title,loc='left',fontsize=12,color=INK,fontweight='bold',pad=18)
    ax.text(0,1.02,sub,transform=ax.transAxes,fontsize=9,color=INK2)
    for s in ['top','right']: ax.spines[s].set_visible(False)
    for s in ['left','bottom']: ax.spines[s].set_color(GRID)
    ax.grid(axis='y',color=GRID,lw=.8); ax.tick_params(colors=INK2,labelsize=9)
    ax.set_xlim(1,63)
for ax in axs[1]: ax.set_xlabel('optimizer step',color=INK2,fontsize=9)
fig.suptitle('Qwen3-4B-Base DeepScaleR GRPO (RL-Zero) · training trajectory, steps 2–62',x=0.01,ha='left',fontsize=14,color=INK,fontweight='bold')
fig.text(0.01,0.925,'Surviving checkpoint lineage stitched from 4 W&B runs. Faint = per step; solid = 5-step centered mean.',fontsize=9.5,color=INK2)
fig.tight_layout(rect=(0,0,1,0.9)); fig.savefig('deepscaler_grpo_trajectory.png',dpi=150,facecolor=BG)
