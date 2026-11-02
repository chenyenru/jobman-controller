import json,pathlib,time
from score import score
r=pathlib.Path(__file__).parent
rows=json.loads((r/'aime-2025-openinstruct-qwen3-4b-base-32samples-rows.json').read_text())
results=[]
for row in rows:
 hits=sum(score(s,row['ground_truth'])['correct'] for s in row['completions'])
 results.append({'problem_idx':row['problem_idx'],'published_correct':row['pass_count'],'rescored_correct':hits})
 p=r/'reference-rescore.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'at':time.time(),'problems_completed':len(results),'published_correct':sum(x['published_correct'] for x in results),'rescored_correct':sum(x['rescored_correct'] for x in results),'rows':results},indent=2));t.replace(p)
print(json.dumps({'published_correct':sum(x['published_correct'] for x in results),'rescored_correct':sum(x['rescored_correct'] for x in results),'total':960}))
