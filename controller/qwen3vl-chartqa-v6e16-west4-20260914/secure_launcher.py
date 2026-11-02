from pathlib import Path

path = Path('/home/rebecca/controller/qwen3vl-chartqa-v6e16-west4-20260914/launch_one.sh')
data = path.read_text()
needle = 'readonly source="$root/source-$source_sha"\n'
addition = '''readonly source="$root/source-$source_sha"
readonly external_run_id=$(python3 -c "import json; print(json.load(open('$root/claim.json'))['run_id'])")
readonly claim=$(python3 -c "import json; print(json.load(open('$root/claim.json'))['claim_token'])")
'''
assert data.count(needle) == 1
path.write_text(data.replace(needle, addition))
