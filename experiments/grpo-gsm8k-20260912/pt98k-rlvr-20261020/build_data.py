"""Build the RL prompt sequences of the two PostTraining9.8k SFT -> RLVR continuations (controller, CPU).

  tools-venv/bin/python -I build_data.py

The SFT (gemma4-26b-a4b-posttraining98k-sft-20261020, MaxText d1e1677e, datasets 5.0.1) trained on
  streaming json(train.jsonl) -> per-epoch IterableDataset.shuffle(seed=42+epoch, buffer 9,888) -> concatenate_datasets
then split the 2-shard stream round-robin over its 4 data-loading hosts, 16 rows per microbatch, 2 microbatches per update.
This reproduces that global row order with the pinned datasets, checks it the way the SFT's HFDataSource splits it, and
writes, in RL step order:
  run A (start SFT update 309): the SFT's rows for updates 310-618 (= epoch 2, the seed-43 shuffle) -> 309 RL steps x 32
  run B (start SFT update 103): the SFT's rows for updates 104-618                                   -> 515 RL steps x 32
  run C (base model, 2026-10-22): the SFT's rows for updates 1-618 (both epochs)                       -> 618 RL steps x 32
Each RL step k of a run holds exactly the 32 rows the SFT trained on at update start+k.
"""
import hashlib
import json
from pathlib import Path

import datasets
from datasets.distributed import split_dataset_by_node
import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SFT_DIR = Path('/home/rebecca/gemma4-posttraining98k-sft-20261020')
JSONL = SFT_DIR / 'data/train.jsonl'
PARQUET = SFT_DIR / 'data/raw/train-00000-of-00001.parquet'
JSONL_SHA = 'f033156ee366d48193143667107d14a5363973ebf58fdef054905a74a9c208c1'
PARQUET_SHA = '944e5d13bd07051965a23a40413f8f6ba1b13a80341ed1ce5505e5389806b469'
N, BATCH, MICRO, LOADING_HOSTS, EPOCHS, SEED = 9888, 32, 16, 4, 2, 42
UPDATES = EPOCHS * N // BATCH  # 618
RUNS = {'A': dict(start_update=309), 'B': dict(start_update=103), 'C': dict(start_update=0)}   # C: RL-Zero from the base, all 618


def sha256(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sft_stream(path):
  """MaxText d1e1677e hf_data_processing: shuffle each epoch with seed+i, then concatenate (full buffer, as run_train)."""
  original = datasets.IterableDataset.shuffle

  def full(self, seed=None, generator=None, buffer_size=1000):
    del buffer_size
    return original(self, seed=seed, generator=generator, buffer_size=N)
  datasets.IterableDataset.shuffle = full
  try:
    ds = datasets.load_dataset('json', data_files=str(path), split='train', streaming=True)
    return datasets.concatenate_datasets([ds.shuffle(seed=SEED + i) for i in range(EPOCHS)])
  finally:
    datasets.IterableDataset.shuffle = original


def main():
  assert datasets.__version__ == '5.0.1', datasets.__version__
  assert sha256(JSONL) == JSONL_SHA and sha256(PARQUET) == PARQUET_SHA
  rows = [json.loads(line) for line in JSONL.read_text().splitlines()]
  table = pq.read_table(PARQUET).to_pylist()
  assert len(rows) == len(table) == N
  for i, (r, t) in enumerate(zip(rows, table)):  # train.jsonl row i is parquet row i (prepare_data.py keeps source order)
    assert [m['role'] for m in t['messages']] == ['user', 'assistant'], i
    assert (r['question'], r['answer']) == (t['messages'][0]['content'], t['messages'][1]['content']), i
  key = {}
  for i, r in enumerate(rows):
    key.setdefault((r['question'], r['answer']), []).append(i)
  dup = {k: v for k, v in key.items() if len(v) > 1}

  def index(r, seen):
    cands = key[(r['question'], r['answer'])]
    j = seen.get(cands[0], 0)
    seen[cands[0]] = j + 1
    return cands[j % len(cands)]  # identical rows: same prompt, target and (checked below) answers

  stream = sft_stream(JSONL)
  seen = {}
  order = [index(r, seen) for r in stream]
  assert len(order) == EPOCHS * N
  for e in range(EPOCHS):
    assert sorted(order[e * N:(e + 1) * N]) == list(range(N)), e
  for ids in dup.values():  # duplicated (question, answer) rows must also agree on the reward answers
    assert len({(table[i]['reference_answer'], table[i]['canonical_final_answer']) for i in ids}) == 1, ids
  # The SFT's HFDataSource: 2 stream shards < 4 loading hosts -> n_shards=4 round-robin; each host contributes 4 rows to
  # every 16-row microbatch. Every microbatch must be exactly the 16 rows of the global order.
  stream = sft_stream(JSONL)
  assert getattr(stream, 'n_shards', 1) == 2 and 2 < LOADING_HOSTS
  host_rows = []
  for h in range(LOADING_HOSTS):
    part = split_dataset_by_node(stream, world_size=LOADING_HOSTS, rank=h)
    host_rows.append([(r['question'], r['answer']) for r in part])
  per = MICRO // LOADING_HOSTS
  ref_keys = [(rows[i]['question'], rows[i]['answer']) for i in order]
  for k in range(EPOCHS * N // MICRO):
    got = sorted(x for hr in host_rows for x in hr[k * per:(k + 1) * per])
    assert got == sorted(ref_keys[k * MICRO:(k + 1) * MICRO]), k
  updates = [order[u * BATCH:(u + 1) * BATCH] for u in range(UPDATES)]
  out = HERE / 'data'
  out.mkdir(exist_ok=True)
  sft = dict(schema='sft-order-v1', datasets=datasets.__version__, maxtext='d1e1677e63148c14a96006c31d917ba5bc9b5034',
             train_jsonl_sha256=JSONL_SHA, parquet_sha256=PARQUET_SHA, rows=N, epochs=EPOCHS, seeds=[SEED, SEED + 1],
             shuffle_buffer=N, loading_hosts=LOADING_HOSTS, microbatch_rows=MICRO, update_rows=BATCH, updates=UPDATES,
             duplicate_row_groups=len(dup), global_order=order)
  (out / 'sft-order.json').write_text(json.dumps(sft) + '\n')
  summary = dict(sft_order_sha256=sha256(out / 'sft-order.json'), runs={})
  for name, run in RUNS.items():
    start = run['start_update']
    steps = UPDATES - start
    cols = {k: [] for k in ('rl_step', 'sft_update', 'row_index', 'id', 'dataset', 'question', 'reference_answer',
                            'canonical_final_answer', 'problem_group_sha256')}
    for k in range(1, steps + 1):
      for i in updates[start + k - 1]:  # RL step k <-> SFT update start+k (1-based)
        t = table[i]
        for c, v in (('rl_step', k), ('sft_update', start + k), ('row_index', i), ('id', t['id']), ('dataset', t['dataset']),
                     ('question', rows[i]['question']), ('reference_answer', t['reference_answer']),
                     ('canonical_final_answer', t['canonical_final_answer']), ('problem_group_sha256', t['problem_group_sha256'])):
          cols[c].append(v)
    d = out / name
    d.mkdir(exist_ok=True)
    pq.write_table(pa.table(cols), d / 'train.parquet')
    blocks = [sorted(updates[start + k - 1]) for k in range(1, steps + 1)]
    (d / 'step-blocks.json').write_text(json.dumps(blocks))  # the entry's data-order guard
    manifest = dict(run=name, start_sft_update=start, rl_steps=steps, prompts=steps * BATCH,
                    unique_rows=len(set(cols['row_index'])), sft_updates=[start + 1, UPDATES],
                    parquet_sha256=sha256(d / 'train.parquet'), sft_order_sha256=summary['sft_order_sha256'],
                    step_blocks_sha256=hashlib.sha256(json.dumps(blocks).encode()).hexdigest(),
                    first_step_rows=updates[start], last_step_rows=updates[UPDATES - 1])
    (d / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    summary['runs'][name] = {k: v for k, v in manifest.items() if not k.endswith('_rows')}
  print(json.dumps(summary, indent=1))


if __name__ == '__main__':
  main()
