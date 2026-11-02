"""Summarize the paged-decode benchmark: speed per variant and greedy agreement with dense.

Reads profile/paged-bench/ (greedy-<variant>-rank<r>.json fetched from the workers) and
logs/bench-paged-<i>.log copies in profile/paged-bench/logs/.
"""
import json,re,statistics,sys
from pathlib import Path
D=Path('/home/rebecca/geo3k-8b-v5p64-20261009/profile/paged-bench')
measured={};failed={}
for f in sorted((D/'logs').glob('bench-paged-*.log')):
    for line in f.read_text(errors='replace').splitlines():
        if not line.startswith('BENCH '):continue
        e=json.loads(line[6:])
        if e['event']=='measured':measured.setdefault(e['variant'],[]).append(e)
        if e['event']=='failed':failed.setdefault(e['variant'],[]).append(e['error'])
print('variant | decode s (warm, median over hosts) | decode ms/step | chunk s | max/mean generated | peak HBM GiB (max chip)')
for v,rows in measured.items():
    dec=[r['decode_sec'][1] for r in rows if r['decode_sec'][1]];ms=[r['decode_ms_per_step_warm'] for r in rows if r['decode_ms_per_step_warm']]
    ch=[r['chunk_sec'][1] for r in rows]
    peak=max(c['peak_gib'] for r in rows for c in r['memory'])
    print(f"{v} | {statistics.median(dec):.1f} | {statistics.median(ms):.2f} | {statistics.median(ch):.1f} | "
          f"{statistics.median(r['max_generated'][1] for r in rows)}/{statistics.median(r['mean_generated'] for r in rows):.0f} | {peak}")
for v,errs in failed.items():print('FAILED',v,errs[0][:400])
dense={int(re.search(r'rank(\d+)',f.name).group(1)):json.loads(f.read_text()) for f in D.glob('greedy-dense-rank*.json')}
for v in sorted({f.name.split('-rank')[0][len('greedy-'):] for f in D.glob('greedy-*-rank*.json')}-{'dense'}):
    prefixes=[];identical=0;n=0;dlp=[]
    for f in D.glob(f'greedy-{v}-rank*.json'):
        r=int(re.search(r'rank(\d+)',f.name).group(1));g=json.loads(f.read_text());b=dense.get(r)
        if not b:continue
        for i,(a,c) in enumerate(zip(g['tokens'],b['tokens'])):
            k=0
            while k<min(len(a),len(c)) and a[k]==c[k]:k+=1
            prefixes.append(k);identical+=a==c;n+=1
            if g.get('logprobs') and b.get('logprobs'):
                dlp+=[abs(x-y) for x,y in zip(g['logprobs'][i][:k],b['logprobs'][i][:k])]
    if n:print(f"{v} vs dense greedy (512 tok): {identical}/{n} identical, median common prefix {statistics.median(prefixes)} tokens, "
               f"min {min(prefixes)}; mean |dlogprob| on common prefix {statistics.mean(dlp) if dlp else float('nan'):.4f}, max {max(dlp) if dlp else float('nan'):.3f}")
