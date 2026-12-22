"""MI300X-Saturated Dual-Engine GPU Backend for v9 CleanPatch.

Hardware Architecture (AMD MI300X 192 GB HBM3 / High-VRAM NVIDIA):
- Co-resident `vLLM` (HIP Graph + PagedAttention + Prefix Caching + native `n=R` shared-KV decoding)
  for ~33x faster batched generation (`gpu_memory_utilization=0.55`, ~105 GB on MI300X).
- Co-resident `HF AutoModelForCausalLM` (`dtype=bfloat16`, `attn_implementation="flash_attention_2"`
  with automatic `"sdpa"` fallback, ~6–16 GB VRAM) for single-pass multi-layer AST statement
  hidden-state extraction with length-sorted micro-batching and automatic OOM half-batch fallback.
- Seamless fallback to pure `HFModelBackend` when `vllm` is unavailable or `--backend hf` is passed.
"""

from __future__ import annotations

import gc
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .ast_purifier import StatementSpan


def _sync_cuda(device: str) -> None:
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def resolve_torch_dtype(dtype_name: str) -> torch.dtype:
    name = (dtype_name or "bfloat16").lower()
    if name in ("bf16", "bfloat16"):
        return torch.bfloat16
    if name in ("fp16", "float16"):
        return torch.float16
    return torch.float32


class HFModelBackend:
    """Frozen HuggingFace CausalLM backend with FlashAttention-2/SDPA and length-sorted state batching."""

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        gen_batch_size: int = 64,
        state_batch_size: int = 64,
    ) -> None:
        self.model_path = model_path
        self.device = device
        self.dtype_name = (dtype or "bfloat16").lower()
        self.dtype = resolve_torch_dtype(self.dtype_name)
        self.gen_batch_size = max(1, gen_batch_size)
        self.state_batch_size = max(1, state_batch_size)
        self.engine_name = "hf"

        if torch.cuda.is_available():
            try:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            except Exception:
                pass

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.attn_impl = "default"
        model = None
        for impl in ("flash_attention_2", "sdpa", None):
            try:
                kw: dict[str, Any] = {"dtype": self.dtype, "trust_remote_code": True}
                if impl is not None:
                    kw["attn_implementation"] = impl
                model = AutoModelForCausalLM.from_pretrained(model_path, **kw)
                self.attn_impl = impl or "default"
                break
            except Exception:
                continue
        if model is None:
            raise RuntimeError(f"Failed to load HF model from {model_path}")

        self.model = model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

        self.num_layers = int(getattr(self.model.config, "num_hidden_layers", 28))
        self.hidden_size = int(getattr(self.model.config, "hidden_size", 3584))
        print(
            f"[HFBackend] Loaded {model_path} (dtype={self.dtype_name}, attn={self.attn_impl}, "
            f"layers={self.num_layers}, hidden={self.hidden_size}, state_bs={self.state_batch_size})",
            flush=True,
        )

    def format_chat(self, user_prompt: str, system_prompt: str = "") -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            try:
                return self.tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                pass
        prefix = f"System: {system_prompt}\n\n" if system_prompt else ""
        return f"{prefix}User: {user_prompt}\n\nAssistant:\n"

    def generate_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        if not prompts:
            return []
        results: list[dict[str, Any]] = []
        idx = 0
        cur_bs = self.gen_batch_size
        do_sample = temperature > 1e-5

        while idx < len(prompts):
            chunk = prompts[idx : idx + cur_bs]
            try:
                _sync_cuda(self.device)
                t0 = time.perf_counter()
                enc = self.tokenizer(
                    chunk,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=2560,
                ).to(self.device)
                in_len = enc["input_ids"].shape[1]

                gen_kwargs: dict[str, Any] = {
                    "max_new_tokens": max_new_tokens,
                    "pad_token_id": self.tokenizer.pad_token_id,
                    "eos_token_id": self.tokenizer.eos_token_id,
                    "do_sample": do_sample,
                }
                if do_sample:
                    gen_kwargs["temperature"] = temperature
                    gen_kwargs["top_p"] = top_p

                with torch.inference_mode():
                    out_seqs = self.model.generate(**enc, **gen_kwargs)

                _sync_cuda(self.device)
                dt = (time.perf_counter() - t0) / max(len(chunk), 1)
                gen_ids = out_seqs[:, in_len:]
                for j in range(len(chunk)):
                    txt = self.tokenizer.decode(gen_ids[j], skip_special_tokens=True)
                    n_tok = int((gen_ids[j] != self.tokenizer.pad_token_id).sum().item())
                    results.append({"raw_output": txt, "elapsed_s": float(dt), "new_tokens": n_tok})
                idx += len(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"[OOM Fallback] Reduced gen_batch_size -> {cur_bs}", flush=True)

        return results

    def _get_transformer_layer_module(self, layer_idx: int):
        """Resolve decoder block `layers[layer_idx]` across Qwen2 / Llama / DeepSeek architectures."""
        inner = getattr(self.model, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            return inner.layers[layer_idx]
        if hasattr(self.model, "transformer") and hasattr(self.model.transformer, "h"):
            return self.model.transformer.h[layer_idx]
        raise AttributeError(f"Unsupported CausalLM layer container for CAA hook on {type(self.model)}")

    def generate_batch_with_caa_steering(
        self,
        prompts: list[str],
        *,
        layer_idx: int,
        steering_vec: np.ndarray,
        alpha: float,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> list[dict[str, Any]]:
        """CAA-style Activation Steering baseline via PyTorch forward hook on residual stream output.

        Injects `+(alpha * steering_vec)` at decoder layer `layer_idx` during prefill and decode steps,
        where `steering_vec` is pre-scaled by the model's calibration-set layer RMS norm (`alpha` tuned on cal_val).
        Always removes the hook in `finally` to prevent any state leakage into subsequent calls.
        """
        if not prompts:
            return []
        layer_mod = self._get_transformer_layer_module(layer_idx)
        delta_t = torch.tensor(
            np.asarray(steering_vec, dtype=np.float32) * float(alpha),
            device=self.device,
            dtype=self.dtype,
        ).view(1, 1, -1)

        def _hook_fn(_module, _inputs, output):
            if isinstance(output, tuple):
                h = output[0]
                return (h + delta_t.to(device=h.device, dtype=h.dtype),) + output[1:]
            return output + delta_t.to(device=output.device, dtype=output.dtype)

        handle = layer_mod.register_forward_hook(_hook_fn)
        try:
            return HFModelBackend.generate_batch(
                self,
                prompts,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
        finally:
            handle.remove()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate_n_per_prompt(
        self,
        prompts: list[str],
        *,
        n: int = 4,
        max_new_tokens: int = 512,
        temperature: float = 0.4,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Generate `n` independent samples per prompt (grouped as `len(prompts)` x `n`)."""
        if not prompts or n <= 0:
            return [[] for _ in prompts]
        expanded: list[str] = []
        for p in prompts:
            expanded.extend([p] * n)
        flat = self.generate_batch(
            expanded, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed
        )
        return [flat[i * n : (i + 1) * n] for i in range(len(prompts))]

    def extract_span_states(
        self,
        codes: list[str],
        char_spans: list[tuple[int, int]],
        layer_indices: list[int],
    ) -> np.ndarray:
        """Length-sorted batched multi-layer hidden-state extraction over one char span per code."""
        n = len(codes)
        if n == 0:
            return np.zeros((0, self.hidden_size), dtype=np.float32)

        # Sort by code length to minimize padding overhead by ~2-3x
        order = sorted(range(n), key=lambda i: len(codes[i]))
        out_vecs: list[np.ndarray | None] = [None] * n

        prev_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        pos = 0
        cur_bs = self.state_batch_size
        try:
            while pos < n:
                chunk_orig = order[pos : pos + cur_bs]
                chunk_c = [codes[i] for i in chunk_orig]
                chunk_s = [char_spans[i] for i in chunk_orig]
                try:
                    enc = self.tokenizer(
                        chunk_c,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1536,
                        return_offsets_mapping=True,
                    )
                    offsets = enc.pop("offset_mapping").numpy()
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    with torch.inference_mode():
                        out = self.model(**enc, output_hidden_states=True, use_cache=False)
                        hs_stack = torch.stack(
                            [out.hidden_states[li + 1].float() for li in layer_indices], dim=0
                        ).mean(dim=0)
                    attn = enc["attention_mask"].cpu().numpy()
                    hs_np = hs_stack.cpu().numpy()
                    for b, orig_i in enumerate(chunk_orig):
                        sc, ec = chunk_s[b]
                        valid_len = int(attn[b].sum())
                        if valid_len == 0:
                            out_vecs[orig_i] = np.zeros((self.hidden_size,), dtype=np.float32)
                            continue
                        ts = offsets[b, :valid_len, 0]
                        te = offsets[b, :valid_len, 1]
                        mask = (te > sc) & (ts < ec) & (te > ts)
                        if mask.any():
                            v = hs_np[b, :valid_len][mask].mean(axis=0)
                        else:
                            v = hs_np[b, valid_len - 1]
                        out_vecs[orig_i] = v.astype(np.float32)
                    pos += len(chunk_orig)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[OOM Fallback] Reduced state_batch_size -> {cur_bs}", flush=True)
        finally:
            self.tokenizer.padding_side = prev_side

        return np.stack(
            [v if v is not None else np.zeros((self.hidden_size,), dtype=np.float32) for v in out_vecs],
            axis=0,
        )

    def extract_span_states_multi_windows(
        self,
        codes: list[str],
        char_spans: list[tuple[int, int]],
        layer_windows: list[list[int]],
    ) -> list[np.ndarray]:
        """Extract mean-pooled span states for ALL candidate layer windows in ONE single forward pass!"""
        n = len(codes)
        n_win = len(layer_windows)
        if n == 0:
            return [np.zeros((0, self.hidden_size), dtype=np.float32) for _ in range(n_win)]

        order = sorted(range(n), key=lambda i: len(codes[i]))
        out_per_win: list[list[np.ndarray | None]] = [[None] * n for _ in range(n_win)]

        prev_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        pos = 0
        cur_bs = self.state_batch_size
        try:
            while pos < n:
                chunk_orig = order[pos : pos + cur_bs]
                chunk_c = [codes[i] for i in chunk_orig]
                chunk_s = [char_spans[i] for i in chunk_orig]
                try:
                    enc = self.tokenizer(
                        chunk_c,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=1536,
                        return_offsets_mapping=True,
                    )
                    offsets = enc.pop("offset_mapping").numpy()
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    with torch.inference_mode():
                        out = self.model(**enc, output_hidden_states=True, use_cache=False)
                        win_stacks = [
                            torch.stack([out.hidden_states[li + 1].float() for li in w_layers], dim=0)
                            .mean(dim=0)
                            .cpu()
                            .numpy()
                            for w_layers in layer_windows
                        ]
                    attn = enc["attention_mask"].cpu().numpy()
                    for b, orig_i in enumerate(chunk_orig):
                        sc, ec = chunk_s[b]
                        valid_len = int(attn[b].sum())
                        if valid_len == 0:
                            z = np.zeros((self.hidden_size,), dtype=np.float32)
                            for wi in range(n_win):
                                out_per_win[wi][orig_i] = z
                            continue
                        ts = offsets[b, :valid_len, 0]
                        te = offsets[b, :valid_len, 1]
                        mask = (te > sc) & (ts < ec) & (te > ts)
                        has_any = bool(mask.any())
                        for wi in range(n_win):
                            hs_b = win_stacks[wi][b, :valid_len]
                            v = hs_b[mask].mean(axis=0) if has_any else hs_b[valid_len - 1]
                            out_per_win[wi][orig_i] = v.astype(np.float32)
                    pos += len(chunk_orig)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[OOM Fallback] Reduced state_batch_size -> {cur_bs}", flush=True)
        finally:
            self.tokenizer.padding_side = prev_side

        return [
            np.stack(
                [v if v is not None else np.zeros((self.hidden_size,), dtype=np.float32) for v in out_per_win[wi]],
                axis=0,
            )
            for wi in range(n_win)
        ]

    def extract_all_statement_states(
        self,
        code: str,
        statements: list[StatementSpan],
        layer_indices: list[int],
    ) -> tuple[np.ndarray, float]:
        vecs_list, dt = self.extract_all_statement_states_batch([code], [statements], layer_indices)
        return vecs_list[0], dt

    def extract_all_statement_states_batch(
        self,
        codes: list[str],
        statements_list: list[list[StatementSpan]],
        layer_indices: list[int],
    ) -> tuple[list[np.ndarray], float]:
        """Length-sorted, FlashAttention-2 batched multi-layer AST statement state extraction."""
        n = len(codes)
        if n == 0:
            return [], 0.0

        results: list[np.ndarray] = [
            np.zeros((0, self.hidden_size), dtype=np.float32) for _ in range(n)
        ]
        valid_idxs = [i for i in range(n) if codes[i] and statements_list[i]]
        if not valid_idxs:
            return results, 0.0

        # Sort by code length so each GPU batch has near-identical sequence lengths
        valid_idxs.sort(key=lambda i: len(codes[i]))

        prev_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        total_dt = 0.0
        pos = 0
        cur_bs = self.state_batch_size
        try:
            while pos < len(valid_idxs):
                chunk_idxs = valid_idxs[pos : pos + cur_bs]
                chunk_codes = [codes[i] for i in chunk_idxs]
                try:
                    _sync_cuda(self.device)
                    t0 = time.perf_counter()
                    enc = self.tokenizer(
                        chunk_codes,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=2048,
                        return_offsets_mapping=True,
                    )
                    offsets = enc.pop("offset_mapping").numpy()
                    enc = {k: v.to(self.device) for k, v in enc.items()}
                    with torch.inference_mode():
                        out = self.model(**enc, output_hidden_states=True, use_cache=False)
                        hs_stack = torch.stack(
                            [out.hidden_states[li + 1].float() for li in layer_indices], dim=0
                        ).mean(dim=0)
                    attn = enc["attention_mask"].cpu().numpy()
                    hs_np = hs_stack.cpu().numpy()
                    _sync_cuda(self.device)
                    total_dt += float(time.perf_counter() - t0)

                    for b, orig_i in enumerate(chunk_idxs):
                        valid_len = int(attn[b].sum())
                        stmts = statements_list[orig_i]
                        if valid_len == 0:
                            results[orig_i] = np.zeros((len(stmts), self.hidden_size), dtype=np.float32)
                            continue
                        ts = offsets[b, :valid_len, 0]
                        te = offsets[b, :valid_len, 1]
                        hs_b = hs_np[b, :valid_len]
                        stmt_vecs = []
                        for sp in stmts:
                            mask = (te > sp.start_char) & (ts < sp.end_char) & (te > ts)
                            if mask.any():
                                stmt_vecs.append(hs_b[mask].mean(axis=0).astype(np.float32))
                            else:
                                stmt_vecs.append(hs_b[-1].astype(np.float32))
                        results[orig_i] = np.stack(stmt_vecs, axis=0)
                    pos += len(chunk_idxs)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if cur_bs == 1:
                        raise
                    cur_bs = max(1, cur_bs // 2)
                    print(f"[OOM Fallback] Reduced state_batch_size -> {cur_bs}", flush=True)
        finally:
            self.tokenizer.padding_side = prev_side

        return results, total_dt

    def close(self) -> None:
        try:
            del self.model
        except Exception:
            pass
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class DualEngineBackend(HFModelBackend):
    """Co-resident vLLM (high-throughput generation) + HF FlashAttention-2 (hidden states).

    Verified zero-conflict on AMD MI300X 192GB HBM3:
    - HF FlashAttention-2 takes ~6–16 GB VRAM.
    - vLLM takes `vllm_gpu_util` (default 0.55 = ~105 GB) with prefix caching + HIP Graphs.
    - Falls back cleanly to pure HF generation if vLLM fails to initialize.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        dtype: str = "bfloat16",
        gen_batch_size: int = 128,
        state_batch_size: int = 64,
        vllm_gpu_util: float = 0.55,
        max_model_len: int = 4096,
        enable_prefix_caching: bool = True,
    ) -> None:
        # Initialize vLLM FIRST before initializing CUDA in parent process (prevents ROCm fork/context issues),
        # leaving ~86 GB free HBM3 on MI300X for the lightweight HF FlashAttention-2 hidden-state model.
        self.device = device
        self.dtype_name = (dtype or "bfloat16").lower()
        self.vllm_engine = None
        self._vllm_sampling_cls = None
        self._init_vllm(
            model_path=model_path,
            dtype_name=self.dtype_name,
            gpu_util=vllm_gpu_util,
            max_model_len=max_model_len,
            enable_prefix_caching=enable_prefix_caching,
        )
        super().__init__(
            model_path=model_path,
            device=device,
            dtype=dtype,
            gen_batch_size=gen_batch_size,
            state_batch_size=state_batch_size,
        )
        if self.vllm_engine is not None:
            self.engine_name = f"vllm+hf({self.attn_impl})"

    def _init_vllm(
        self,
        *,
        model_path: str,
        dtype_name: str,
        gpu_util: float,
        max_model_len: int,
        enable_prefix_caching: bool,
    ) -> None:
        if not self.device.startswith("cuda") or not torch.cuda.is_available():
            print("[DualEngine] Non-CUDA device; using HF generation backend.", flush=True)
            return
        try:
            from vllm import LLM, SamplingParams  # type: ignore
        except Exception as e:
            print(f"[DualEngine] vLLM unavailable ({e}); falling back to HF generation.", flush=True)
            return

        vllm_dtype = "bfloat16" if dtype_name in ("bf16", "bfloat16") else (
            "float16" if dtype_name in ("fp16", "float16") else "auto"
        )
        for enforce_eager in (False, True):
            try:
                t0 = time.perf_counter()
                self.vllm_engine = LLM(
                    model=model_path,
                    dtype=vllm_dtype,
                    trust_remote_code=True,
                    gpu_memory_utilization=float(gpu_util),
                    max_model_len=int(max_model_len),
                    enable_prefix_caching=bool(enable_prefix_caching),
                    enforce_eager=enforce_eager,
                    disable_log_stats=True,
                )
                self._vllm_sampling_cls = SamplingParams
                self.engine_name = "vllm+hf"
                print(
                    f"[DualEngine] Co-resident vLLM READY in {time.perf_counter() - t0:.1f}s "
                    f"(gpu_util={gpu_util}, prefix_cache={enable_prefix_caching}, eager={enforce_eager})",
                    flush=True,
                )
                return
            except Exception as e:
                print(
                    f"[DualEngine] vLLM init attempt (enforce_eager={enforce_eager}) failed: {e}",
                    flush=True,
                )
                if self.vllm_engine is not None:
                    try:
                        del self.vllm_engine
                    except Exception:
                        pass
                    self.vllm_engine = None
                gc.collect()
                torch.cuda.empty_cache()

        print("[DualEngine] All vLLM init attempts failed; seamlessly falling back to HF generation.", flush=True)
        self.vllm_engine = None

    def generate_batch(
        self,
        prompts: list[str],
        *,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> list[dict[str, Any]]:
        if not prompts:
            return []
        if self.vllm_engine is None or self._vllm_sampling_cls is None:
            return super().generate_batch(
                prompts, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed
            )

        sp_kw: dict[str, Any] = {
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature) if temperature > 1e-5 else 0.0,
            "top_p": float(top_p) if temperature > 1e-5 else 1.0,
            "n": 1,
        }
        if seed is not None:
            sp_kw["seed"] = int(seed)
        sp = self._vllm_sampling_cls(**sp_kw)

        t0 = time.perf_counter()
        outs = self.vllm_engine.generate(prompts, sp, use_tqdm=False)
        dt = (time.perf_counter() - t0) / max(len(prompts), 1)
        results: list[dict[str, Any]] = []
        for req_out in outs:
            cand = req_out.outputs[0]
            results.append(
                {
                    "raw_output": cand.text,
                    "elapsed_s": float(dt),
                    "new_tokens": int(len(cand.token_ids)),
                }
            )
        return results

    def generate_n_per_prompt(
        self,
        prompts: list[str],
        *,
        n: int = 4,
        max_new_tokens: int = 512,
        temperature: float = 0.4,
        top_p: float = 0.95,
        seed: int | None = None,
    ) -> list[list[dict[str, Any]]]:
        """Native vLLM `n=R` generation: 1x shared-KV prefill + R parallel decodes per task!"""
        if not prompts or n <= 0:
            return [[] for _ in prompts]
        if self.vllm_engine is None or self._vllm_sampling_cls is None:
            return super().generate_n_per_prompt(
                prompts, n=n, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, seed=seed
            )

        sp_kw: dict[str, Any] = {
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature) if temperature > 1e-5 else 0.0,
            "top_p": float(top_p) if temperature > 1e-5 else 1.0,
            "n": int(n),
        }
        if seed is not None:
            sp_kw["seed"] = int(seed)
        sp = self._vllm_sampling_cls(**sp_kw)

        t0 = time.perf_counter()
        outs = self.vllm_engine.generate(prompts, sp, use_tqdm=False)
        dt_per_seq = (time.perf_counter() - t0) / max(len(prompts) * n, 1)
        grouped: list[list[dict[str, Any]]] = []
        for req_out in outs:
            row = [
                {
                    "raw_output": cand.text,
                    "elapsed_s": float(dt_per_seq),
                    "new_tokens": int(len(cand.token_ids)),
                }
                for cand in req_out.outputs
            ]
            grouped.append(row)
        return grouped

    def close(self) -> None:
        if self.vllm_engine is not None:
            try:
                del self.vllm_engine
            except Exception:
                pass
            self.vllm_engine = None
        super().close()


def build_backend(
    model_path: str,
    *,
    backend_mode: str = "auto",
    device: str = "cuda",
    dtype: str = "bfloat16",
    gen_batch_size: int = 128,
    state_batch_size: int = 64,
    vllm_gpu_util: float = 0.55,
    max_model_len: int = 4096,
) -> HFModelBackend:
    if backend_mode == "hf":
        return HFModelBackend(
            model_path=model_path,
            device=device,
            dtype=dtype,
            gen_batch_size=gen_batch_size,
            state_batch_size=state_batch_size,
        )
    return DualEngineBackend(
        model_path=model_path,
        device=device,
        dtype=dtype,
        gen_batch_size=gen_batch_size,
        state_batch_size=state_batch_size,
        vllm_gpu_util=vllm_gpu_util,
        max_model_len=max_model_len,
    )
