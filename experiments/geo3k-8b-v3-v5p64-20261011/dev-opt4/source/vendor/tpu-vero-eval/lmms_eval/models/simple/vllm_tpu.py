"""TPU-flavored vLLM wrapper for lmms-eval.

Thin subclass of `lmms_eval.models.simple.vllm.VLLM` that bypasses the
CUDA / `accelerate.Accelerator()` path and brings up vLLM on TPU using
the in-process JAX backend from `tpu-inference`. Validated on
Qwen3-VL-8B-Instruct at TP=4 on a v5p slice (Phase-5 recipe).

Image/video encoding, chat templating, and registry plumbing are
inherited from the parent. This file owns `__init__` (TPU engine setup)
and overrides `generate_until` to submit the whole task in a single
continuous-batched `.chat()` call instead of the parent's per-`batch_size`
micro-batch loop (which capped concurrency and added a per-chunk
tail-latency barrier — see `generate_until` for details).
"""

from __future__ import annotations

import os
from typing import Optional

from lmms_eval.api.registry import register_model
from lmms_eval.models.simple.vllm import VLLM


class _StubAccelerator:
    """Replacement for `accelerate.Accelerator()` when running single-process on TPU.

    The parent `VLLM` wrapper reads `self.accelerator.is_local_main_process`
    (for log gating) and `self.accelerator.device`. We hand it a fixed shim
    so a missing/unusable CUDA stack never breaks construction.
    """

    is_local_main_process: bool = True
    num_processes: int = 1
    local_process_index: int = 0
    device: str = "tpu:0"


@register_model("vllm_tpu")
class VLLMTPU(VLLM):
    """vLLM wrapper that targets the tpu-inference JAX backend.

    Pre-flight env vars (set if unset; matches the proven Phase-5 recipe):
      - VLLM_ENABLE_V1_MULTIPROCESSING=0
      - TPU_BACKEND_TYPE=jax
      - TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS=1
      - JAX_PLATFORMS=""  (let JAX auto-detect TPU)

    Kwargs of note:
      hbm_utilization: forwarded as `gpu_memory_utilization`. vLLM uses
        that kwarg name on TPU too — it's a fraction of HBM, not CUDA
        VRAM. 0.85 is safe for inference-only (no train step). Lower it
        if you see OOM at engine init.
      max_num_batched_tokens: must be >= per-image multimodal token
        budget. Qwen3-VL images expand to ~16k tokens; 16384 is the
        Phase-5 proven default.

    Dropped vs. parent:
      - `Accelerator()` instantiation (CUDA-only).
      - `enable_sleep_mode=True` (rejected by TPU vLLM platform).
      - `distributed_executor_backend="external_launcher"` (no
        multi-process driver — TPU TP lives inside one process).
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen3-VL-8B-Instruct",
        tensor_parallel_size: int = 4,
        hbm_utilization: float = 0.85,
        batch_size: int = 1,
        max_model_len: Optional[int] = 16384,
        max_num_batched_tokens: int = 16384,
        max_num_seqs: int = 64,
        trust_remote_code: bool = True,
        chat_template: Optional[str] = None,
        system_prompt: Optional[str] = None,
        min_image_pixels: int = 28,
        max_image_pixels: Optional[int] = None,
        image_fixed_size: Optional[int] = None,
        max_frame_num: int = 32,
        disable_log_stats: bool = True,
        **kwargs,
    ) -> None:
        # TPU env vars must be set BEFORE `from vllm import LLM`.
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        os.environ.setdefault("TPU_BACKEND_TYPE", "jax")
        os.environ.setdefault("TUNIX_VLLM_USE_LOCAL_TPU_DEVICE_IDS", "1")
        os.environ.setdefault("JAX_PLATFORMS", "")

        from vllm import LLM  # noqa: E402,F401  (delayed; env vars must be live first)

        # Skip VLLM.__init__'s Accelerator() path — call the grandparent
        # (lmms) directly to set up the base fields the framework relies on.
        from lmms_eval.api.model import lmms

        lmms.__init__(self)

        # Mirror the parent's attribute layout so inherited methods
        # (generate_until, encode_image, encode_video, _maybe_resize_image,
        # _shutdown_engine, clean) keep working unchanged.
        self.model = model
        self.max_frame_num = max_frame_num
        self.min_image_pixels = min_image_pixels
        self.max_image_pixels = int(max_image_pixels) if max_image_pixels and int(max_image_pixels) > 0 else None
        self._enforce_image_resize = self._is_qwen_vl_model(model)

        # Fixed-square resize (vision-compile mitigation). The tpu-inference
        # Qwen3-VL vision encoder is jax.jit'd static on grid_thw, so each
        # distinct image resolution forces a multi-second XLA recompile;
        # ChartQA's varied native sizes => dozens of compiles dominating wall
        # time. Resizing every image to S x S (S a multiple of 32 so vLLM's
        # processor passes it through unchanged) collapses the encoder to ONE
        # compiled shape. Mirrors the proven RL recipe (tunix vero_dataset.py:
        # "Fixed square resize: keeps the vision-patch count SPMD-uniform";
        # ChartQA GRPO uses 512). Default off (preserves native-res accuracy);
        # rounded to the nearest multiple of 32.
        if image_fixed_size and int(image_fixed_size) > 0:
            s = int(image_fixed_size)
            self.image_fixed_size = max(32, round(s / 32) * 32)
            if self.image_fixed_size != s:
                print(f"[vllm_tpu] image_fixed_size {s} -> {self.image_fixed_size} (rounded to multiple of 32)")
            # max_image_pixels would re-resize (via fetch_image) AFTER our fixed
            # square in the inherited encode_image, reintroducing variable
            # grid_thw and defeating the single-compile goal. They're mutually
            # exclusive — fixed size wins.
            if self.max_image_pixels is not None:
                print(f"[vllm_tpu] ignoring max_image_pixels={self.max_image_pixels} (image_fixed_size takes precedence)")
                self.max_image_pixels = None
        else:
            self.image_fixed_size = None
        self.data_parallel_size = 1
        self.disable_log_stats = disable_log_stats
        self.batch_size_per_gpu = int(batch_size)

        self.chat_template = self._resolve_chat_template(chat_template)
        self.system_prompt = self._resolve_system_prompt(system_prompt)
        print(f"System prompt: {self.system_prompt}")

        # Single-process; ranks are fixed at 0/1 so the inherited
        # `tqdm(disable=self.rank != 0)` and log guards stay correct.
        self._rank = 0
        self._world_size = 1
        self.accelerator = _StubAccelerator()
        self.device = self.accelerator.device

        # Strip parent-only / CUDA-only kwargs that vLLM-on-TPU rejects.
        kwargs.pop("enable_sleep_mode", None)
        kwargs.pop("distributed_executor_backend", None)
        kwargs.setdefault("enable_prefix_caching", False)

        # Multi-host bug avoidance: tpu_worker.init_device falls back to
        # `jax.devices()[:total_devices]` (global indices) when no
        # `device_indexes` is supplied — on a v5p-64 slice those first N
        # devices are NOT addressable on workers 1-7, and the very next
        # call to `utils.hbm_usage_gb(self.devices)` crashes with
        # `MemoryStats is only supported for addressable PjRt devices`.
        # Mirror tunix's vllm_sampler.py:260-286 setup — pass the local
        # device IDs explicitly so tpu_worker filters to chips this
        # host actually owns.
        import jax
        local_device_ids = [d.id for d in jax.local_devices()]
        if len(local_device_ids) < tensor_parallel_size:
            raise ValueError(
                f"tensor_parallel_size={tensor_parallel_size} > local TPU "
                f"chips on this host ({len(local_device_ids)}). Drop TP or "
                f"add more local chips."
            )
        additional_config = kwargs.pop("additional_config", {}) or {}
        additional_config.setdefault("sharding", {})
        additional_config["sharding"]["sharding_strategy"] = {
            "expert_parallelism": 1,
            "device_indexes": local_device_ids[:tensor_parallel_size],
            "enable_dp_attention": False,
        }

        self.client = LLM(
            model=self.model,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=hbm_utilization,
            trust_remote_code=trust_remote_code,
            disable_log_stats=disable_log_stats,
            max_model_len=max_model_len,
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_seqs=max_num_seqs,
            seed=1,
            additional_config=additional_config,
            **kwargs,
        )

    @staticmethod
    def _resolve_chat_template(chat_template: Optional[str]) -> Optional[str]:
        if chat_template is None:
            return None
        if os.path.sep in chat_template or chat_template.endswith((".jinja", ".jinja2", ".j2")):
            if not os.path.isfile(chat_template):
                raise FileNotFoundError(f"Chat template file not found: {chat_template}")
            with open(chat_template, "r") as f:
                return f.read()
        return chat_template

    @staticmethod
    def _resolve_system_prompt(system_prompt: Optional[str]) -> Optional[str]:
        if not system_prompt or system_prompt == "default":
            return None
        try:
            if os.path.exists(system_prompt):
                with open(system_prompt, "r") as f:
                    return f.read()
        except OSError:
            pass
        return system_prompt

    def _maybe_resize_image(self, img):
        """Stretch to a fixed S x S square when ``image_fixed_size`` is set.

        Inherited ``encode_image``/``encode_video`` call this before encoding.
        A fixed square gives every image one vision ``grid_thw`` (one XLA
        compile for the encoder). S is a multiple of 32 so vLLM's own
        smart-resize keeps it as-is. When unset, defers to the parent
        (native-resolution path, which reproduces the 0.842 ChartQA number).
        Mirrors the proven RL fixed-square resize (tunix qwen3vl pipeline).
        """
        if self.image_fixed_size:
            from PIL import Image as _Image

            return img.resize((self.image_fixed_size, self.image_fixed_size), _Image.BICUBIC)
        return super()._maybe_resize_image(img)

    def _shutdown_engine(self) -> None:
        """Override parent: no CUDA cache to flush; everything else is best-effort."""
        if getattr(self, "client", None) is not None:
            engine = getattr(self.client, "llm_engine", None)
            if engine is not None:
                core = getattr(engine, "engine_core", None)
                if core is not None and hasattr(core, "shutdown"):
                    core.shutdown()
                elif hasattr(engine, "shutdown"):
                    engine.shutdown()
            elif hasattr(self.client, "shutdown"):
                self.client.shutdown()

        try:
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except Exception:
            pass

        import gc

        gc.collect()

    def generate_until(self, requests):
        """Submit the whole task to vLLM in ONE continuous-batched call.

        The inherited ``VLLM.generate_until`` slices requests into
        ``batch_size``-sized micro-batches and calls ``self.client.chat()``
        once per micro-batch. Each call blocks inside vLLM's ``_run_engine``
        until *every* prompt in that micro-batch finishes, so the engine
        drains to near-idle at every micro-batch tail (the chunk waits on its
        slowest-decoding sequence) and never runs more than ``batch_size``
        sequences concurrently — defeating vLLM continuous batching. On TPU at
        the safe profile (``max_num_seqs=16``, ``batch_size=8``) this capped
        real concurrency at 8 and imposed a ~313x tail-latency barrier across
        the 2500-example ChartQA split (measured ~1.79 s/prompt).

        Here we build every chat message up front, then hand the *entire* batch
        to a single ``.chat()`` call. vLLM's scheduler keeps its queue full and
        runs at ``max_num_seqs`` until the task drains, so finished sequences
        are immediately replaced by queued ones (true continuous batching).

        This does NOT change the vmem-safe profile: compiled XLA shapes are
        bounded by ``max_num_seqs`` / ``max_num_batched_tokens`` per engine
        step, NOT by how many prompts a single ``.chat()`` receives (verified
        against vLLM's v1 scheduler and the tpu-inference runner — the OOM at
        ``BATCH>=32``/``MAX_NUM_SEQS>=64`` was driven by those engine limits,
        which we leave untouched). ChartQA images expand to ~510 tokens median
        (max 780), so the 16384-token step budget fits ~30 images — the eval is
        concurrency-bound (max_num_seqs), not prefill-bound.

        ``VLLM_TPU_GEN_CHUNK`` (default 0 = all-at-once) optionally caps the
        submission size if host RAM is tight on a very large task; any value
        far above ``batch_size`` still preserves continuous batching.

        We also drop the parent's per-task ``_shutdown_engine()`` +
        ``time.sleep(10)``: tearing the engine down after every task's
        ``generate_until`` breaks multi-task profiles, and engine cleanup is
        handled by ``clean()`` / process exit.
        """
        from concurrent.futures import ThreadPoolExecutor

        from PIL import Image
        from vllm import SamplingParams

        if not requests:
            return []

        workers = int(os.getenv("WORKERS", "32"))
        video_exts = (".mp4", ".avi", ".mov", ".flv", ".wmv")
        image_exts = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp")

        # 1. Parse each request into (context, sampling_params, visuals).
        #
        # lmms-eval implements pass@k by repeating the same Instance object k
        # times immediately before calling the model:
        #     cloned_reqs.extend([req] * req.repeats)
        # For TPU/vLLM this is wasteful: the same image is encoded k times and
        # the same prompt is prefetched k times. Collapse consecutive identical
        # Instance objects into one vLLM request with SamplingParams.n=k, then
        # expand the returned candidates back to the response list shape that
        # lmms-eval expects.
        # disable groupping by setting VLLM_TPU_GROUP_PASSK=0
        group_passk = os.getenv("VLLM_TPU_GROUP_PASSK", "1") != "0"
        grouped_requests = []
        i = 0
        while i < len(requests):
            req = requests[i]
            n = 1
            if group_passk:
                while i + n < len(requests) and requests[i + n] is req:
                    n += 1
            grouped_requests.append((req, n))
            i += n

        if group_passk and len(grouped_requests) != len(requests):
            print(f"[vllm_tpu] grouped pass@k requests: {len(requests)} -> {len(grouped_requests)} vLLM prompts")

        parsed = []
        for req, n in grouped_requests:
            contexts, gen_kwargs, doc_to_visual, doc_id, task, split = req.arguments
            gk = dict(gen_kwargs)
            gk.setdefault("max_new_tokens", 1024)
            gk.setdefault("temperature", 0)
            gk.setdefault("top_p", 0.95)
            gk.setdefault("presence_penalty", 0.0)
            gk.setdefault("top_k", -1)
            sampling_params = SamplingParams(
                n=n,
                max_tokens=gk["max_new_tokens"],
                temperature=gk["temperature"],
                top_p=gk["top_p"],
                presence_penalty=gk["presence_penalty"],
                top_k=gk["top_k"],
            )
            visuals = [doc_to_visual(self.task_dict[task][split][doc_id])]
            visuals = [] if None in visuals else self.flatten(visuals)
            parsed.append((contexts, sampling_params, visuals, n))

        # 2. Encode every image/video for the whole task concurrently — one
        #    thread pool, not one per micro-batch (so encode no longer
        #    serializes between generation chunks).
        encoded = [[] for _ in parsed]
        with ThreadPoolExecutor(max_workers=workers) as executor:
            jobs = []  # (req_idx, future, is_video)
            for i, (_, _, visuals, _) in enumerate(parsed):
                for visual in visuals:
                    if isinstance(visual, str) and visual.lower().endswith(video_exts):
                        jobs.append((i, executor.submit(self.encode_video, visual), True))
                    elif isinstance(visual, Image.Image) or (isinstance(visual, str) and visual.lower().endswith(image_exts)):
                        jobs.append((i, executor.submit(self.encode_image, visual), False))
                    # else: unrecognized visual — skipped, mirroring the parent.
            for i, future, is_video in jobs:
                result = future.result()
                encoded[i].extend(result if is_video else [result])

        # 3. Assemble chat messages + aligned per-request sampling params
        #    (vLLM .chat() accepts a Sequence[SamplingParams] of equal length).
        batched_messages = []
        sampling_list = []
        expected_outputs = 0
        for (contexts, sampling_params, _, n), imgs in zip(parsed, encoded):
            messages = []
            if getattr(self, "system_prompt", None):
                messages.append({"role": "system", "content": [{"type": "text", "text": self.system_prompt}]})
            content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}} for img in self.flatten(imgs)]
            content.append({"type": "text", "text": contexts})
            messages.append({"role": "user", "content": content})
            batched_messages.append(messages)
            sampling_list.append(sampling_params)
            expected_outputs += n

        # 4. One continuous-batched call (vLLM's own tqdm reports tok/s).
        chunk = int(os.getenv("VLLM_TPU_GEN_CHUNK", "0")) or len(batched_messages)
        res = []
        for start in range(0, len(batched_messages), chunk):
            kwargs = {
                "messages": batched_messages[start : start + chunk],
                "sampling_params": sampling_list[start : start + chunk],
            }
            if self.chat_template is not None:
                kwargs["chat_template"] = self.chat_template
            responses = self.client.chat(**kwargs)
            for output in responses:
                res.extend(choice.text for choice in output.outputs)

        assert expected_outputs == len(requests), f"grouped requests expected {expected_outputs} outputs for {len(requests)} requests"
        assert len(res) == len(requests), f"got {len(res)} responses for {len(requests)} requests"
        return res
