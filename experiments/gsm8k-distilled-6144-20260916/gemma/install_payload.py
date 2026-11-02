"""Extract a previously staged archive on the same exact prepared SFT claim."""
import argparse,json,shlex
from pathlib import Path
from sft_transport import for_claim
from seal_payload import FILES,ROOT
from checkpoint_lifecycle import atomic

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-id',required=True);args=parser.parse_args()
    t=for_claim(args.run_id);a=json.loads((ROOT/'controller-attempts'/f'{args.run_id}-restore0.json').read_text());b=t.binding
    for x,y in [('run_id','run_id'),('resource_id','resource_id'),('identity','identity'),('cloud_node_id','node_id'),('cloud_create_time','created_at')]:
        if a[x]!=b[y]:raise ValueError('Prepared physical claim changed')
    local=json.loads((ROOT/'staging/latest.json').read_text());remote=json.loads((ROOT/'staging'/f'{args.run_id}-remote.json').read_text())
    from stage_payload import validate_payload,REMOTE_ROOT
    validate_payload(Path(local['payload']),local)
    if remote['run_id']!=args.run_id or remote['node_id']!=b['node_id'] or remote['sha256']!=local['sha256'] or remote['path']!=REMOTE_ROOT+'/payload-'+local['sha256']+'.tar':raise ValueError('Staging receipt mismatch')
    q=dict(archive=remote['path'],root=str(ROOT),digest=local['sha256'],manifest_digest=local['manifest_sha256'],allowed=list(FILES))
    code=(ROOT/'extract_payload.py').read_text()+"\nimport sys\nprint(json.dumps(extract(**json.load(sys.stdin))))\n"
    result=json.loads(t.ssh('python3 -c '+shlex.quote(code),input=json.dumps(q),timeout=180))
    if result.get('archive_sha256')!=local['sha256'] or result.get('manifest_sha256')!=local['manifest_sha256'] or result.get('file_count')!=len(FILES):raise ValueError('Extraction receipt mismatch')
    result.update(run_id=args.run_id,node_id=b['node_id']);atomic(ROOT/'staging'/f'{args.run_id}-installed.json',result);print(json.dumps(result))
if __name__=='__main__':main()
