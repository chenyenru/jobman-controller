"""Pure promotion checks; no scheduling or TPU actions."""
def validate(smoke, worker, durable, review, run_id, protocol_hash):
 if (smoke.get('run_id')!=run_id or worker.get('run_id')!=run_id or review.get('run_id')!=run_id
     or smoke.get('state')!='UPDATE_AND_DURABILITY_VERIFIED_TEXT_REVIEW_REQUIRED'
     or worker.get('exit_code')!=0 or smoke.get('optimizer_step')!=13
     or durable.get('optimizer_step')!=13 or smoke.get('durable')!=durable
     or smoke.get('protocol_hash')!=protocol_hash or durable.get('protocol_hash')!=protocol_hash):
  raise ValueError('Matching successful durable step13 recovery smoke required')
 if not all(review.get(k) is True for k in ['text_review_passed','prompt_alignment_passed','decoding_passed','reward_recheck_passed']):
  raise ValueError('Text, prompt and reward review required')
 expected='gs://rebecca_europe_west4/ngu-sync-grpo/qwen3-4b-base-deepscaler-sync-grpo-20260917/step-00013/COMMITTED.json'
 if durable.get('manifest_uri')!=expected or not durable.get('manifest_sha256') or not review.get('batch_sha256'):
  raise ValueError('Exact reviewed regional checkpoint and batch required')
 return {'protocol_hash':protocol_hash,'from_optimizer_step':13,'reviewed_batch_sha256':review['batch_sha256'],'durable':durable}
