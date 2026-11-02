# Evaluation recovery

`eval-availability-verify.timer` checks READY assigned resources, including future assignments. Per-identity worker checks are throttled to five minutes and use the existing Jobman probe. It does not modify remote access or launch jobs.

The two Europe slots in targets.json are authorized evaluation destinations. Access bootstrap and temporary Hugging Face credential staging are pending explicit slot-scoped approval after automatic review rejection. No unknown or training owner may be displaced. Qwen SFT MATH must not launch while its central claim remains active/unknown.

Frozen recipe: private step934 checkpoint revision549b74c9a5e67dd7d864bffd33d579278ffb19fe; MaxText vLLM adapter, TP1 EP8, BF16, batch4, greedy seed0, zero-shot, EOS248044/248046. MATH: retained152/500, new2048/context4096. GSM8K:0/1319,new1024/context1280. Original prompt/data/template/scoring hashes must match saved protocols before launch; backend/topology differences are retained in manifests.
