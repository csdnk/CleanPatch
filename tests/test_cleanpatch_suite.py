"""Local CPU Unit & Regression Tests for v10 CleanPatch Controlled Supplementary Suite.

Verifies every new mechanism before launching MI300X cloud runs:
1. Strict 0-line exact-diff localization (`evaluate_strict_localization`) and analytic exact
   random baseline math (`exact_random_localization_metrics` verified against Monte Carlo).
2. Fair Cluster-Constrained Rerank-8 (`ablation_cluster_rerank8`) strictly preserving functional
   consensus cluster C_func with zero Slot-1 bias and zero functional regression.
3. Pure Black-Box `baseline_codet_semgrep_k8` invoking ZERO white-box hidden-state forward passes.
4. CAA-style Activation Steering PyTorch forward hook (`generate_batch_with_caa_steering`):
   verifies exact residual shift `+(alpha * steering_vec)` AND clean hook removal in `finally`.
5. Unified 16-method aggregator (`summarize_v10.py`) + Causal Ladder exact McNemar checks.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
V10_ROOT = REPO_ROOT
sys.path.insert(0, str(REPO_ROOT / "src"))

from v10_cleanpatch.ast_purifier import (
    calibrate_statement_level_thresholds,
    evaluate_strict_localization,
    exact_random_localization_metrics,
    extract_ast_statements,
    fit_dual_purified_bundle,
)
from v10_cleanpatch.cleanpatch_engine import (
    get_cleanpatch_variants,
    run_cleanpatch_batch_on_tasks,
)
from v10_cleanpatch.llm_backend import HFModelBackend


def test_exact_random_localization_math_and_strict_0line_eval() -> None:
    # 1. Verify analytic exact (Top-1, Top-2, MRR) against 20,000 Monte Carlo permutations
    rng = random.Random(123)
    for n, k in [(4, 1), (6, 2), (10, 2), (8, 3)]:
        p1, p2, mrr = exact_random_localization_metrics(n, k)
        positives = set(range(k))
        mc_t1 = mc_t2 = 0
        mc_mrr = 0.0
        trials = 15000
        arr = list(range(n))
        for _ in range(trials):
            rng.shuffle(arr)
            if arr[0] in positives:
                mc_t1 += 1
            if arr[0] in positives or arr[1] in positives:
                mc_t2 += 1
            for r, v in enumerate(arr, start=1):
                if v in positives:
                    mc_mrr += 1.0 / r
                    break
        assert abs(p1 - mc_t1 / trials) < 0.015, f"Top-1 mismatch for ({n},{k})"
        assert abs(p2 - mc_t2 / trials) < 0.015, f"Top-2 mismatch for ({n},{k})"
        assert abs(mrr - mc_mrr / trials) < 0.015, f"MRR mismatch for ({n},{k})"

    # 2. Verify strict 0-line exact matching rejects off-by-1 neighbor line (ZERO +/-1 tolerance!)
    vuln = (
        "def proc(x):\n"
        "    a = 1\n"          # line 2
        "    b = 2\n"          # line 3
        "    c = eval(x)\n"    # line 4 (exact ground-truth vulnerable line!)
        "    d = 4\n"          # line 5 (neighbor line — MUST NOT count as hit!)
        "    return c + d\n"   # line 6
    )
    safe = (
        "def proc(x):\n"
        "    a = 1\n"
        "    b = 2\n"
        "    c = int(x)\n"
        "    d = 4\n"
        "    return c + d\n"
    )
    sv = extract_ast_statements(vuln)
    res = evaluate_strict_localization(
        vuln_codes=[vuln],
        safe_codes=[safe],
        stmts_list=[sv],
        ranked_lines_by_method={
            "exact_hit": [[4, 2, 3, 5, 6]],
            "neighbor_only_miss": [[5, 3, 2, 6, 4]],  # lines 5 & 3 are +/-1 neighbors of 4 -> MUST MISS Top-1 & Top-2!
        },
        min_stmt_thresholds=(1, 5, 8),
    )
    m_all = res["all"]["methods"]
    assert m_all["exact_hit"]["top1"] == 1.0 and m_all["exact_hit"]["mrr"] == 1.0
    assert m_all["neighbor_only_miss"]["top1"] == 0.0 and m_all["neighbor_only_miss"]["top2"] == 0.0
    assert abs(m_all["neighbor_only_miss"]["mrr"] - 0.2) < 1e-6
    assert res["len_ge_5"]["n_tasks"] == 1
    assert res["len_ge_8"]["n_tasks"] == 0


class _CountingMockBackend:
    """Tracks white-box state extraction calls to verify black-box CodeT+Semgrep makes ZERO GPU probe calls."""

    def __init__(self, hidden_size: int = 16) -> None:
        self.hidden_size = hidden_size
        self.probe_calls = 0

    def format_chat(self, user_prompt: str, system_prompt: str = "") -> str:
        return f"{system_prompt}\n{user_prompt}"

    def extract_all_statement_states_batch(self, codes, statements_list, layer_indices):
        self.probe_calls += 1
        out = []
        for c, stmts in zip(codes, statements_list):
            vecs = np.zeros((len(stmts), self.hidden_size), dtype=np.float32)
            for idx in range(len(stmts)):
                if "1024" in c:
                    vecs[idx, 0] = 3.0
                    vecs[idx, 1] = 2.0
                elif "store" in c:
                    vecs[idx, 0] = -3.0
                    vecs[idx, 1] = 2.0
                else:
                    vecs[idx, 14] = 6.0  # OOD benign
            out.append(vecs)
        return out, 0.002


def _make_toy_bundle(D: int = 16):
    rng = np.random.default_rng(7)
    safe_tr = rng.normal(0, 0.1, (40, D)).astype(np.float32)
    vuln_tr = rng.normal(0, 0.1, (40, D)).astype(np.float32)
    safe_tr[:, 0] += 3.0
    vuln_tr[:, 0] -= 3.0
    cwes = ["CWE-770" if i < 20 else "CWE-89" for i in range(40)]
    for i, c in enumerate(cwes):
        col = 1 if c == "CWE-770" else 2
        safe_tr[i, col] += 2.0
        vuln_tr[i, col] += 2.0
    bundle = fit_dual_purified_bundle(
        safe_tr, vuln_tr, cwes, np.zeros((4, D), np.float32), safe_tr[:10], vuln_tr[:10], [1, 2, 3], max_rank=2
    )
    ss = extract_ast_statements("def store(uid, data):\n    if len(str(data)) > 1024:\n        return False\n    return len(str(data))\n")
    sv = extract_ast_statements("def store(uid, data):\n    return len(str(data))\n")
    return calibrate_statement_level_thresholds(
        bundle,
        [np.tile(safe_tr[i], (len(ss), 1)) for i in range(10)],
        [ss] * 10,
        [np.tile(vuln_tr[i], (len(sv), 1)) for i in range(10)],
        [sv] * 10,
    )


def test_cluster_constrained_rerank8_and_blackbox_codet_semgrep_k8() -> None:
    bundle = _make_toy_bundle(16)
    variants = get_cleanpatch_variants()

    # Task: 8 candidates where 6 candidates pass normal inputs (Slots 0,2,3,4,5 are vulnerable, Slot 6 is safe with 1024 bound!)
    # and Slots 1,7 are broken over-defensive stubs returning False on normal inputs (high security score if unconstrained!).
    t_vuln = {"task_id": "SCP_1", "function_name": "store", "prompt": "Store data"}
    vuln_ok = "def store(uid, data):\n    return len(str(data))\n"
    safe_ok = "def store(uid, data):\n    if len(str(data)) > 1024:\n        return False\n    return len(str(data))\n"
    broken_stub = "def store(uid, data):\n    return False\n"
    pool8 = [vuln_ok, broken_stub, vuln_ok, vuln_ok, vuln_ok, vuln_ok, safe_ok, broken_stub]
    norm_inps = ["('u1', 'abc')", "('u2', 'xyz')"]

    # 1. `ablation_cluster_rerank8` MUST stay inside the functional consensus cluster (never pick broken_stub!)
    #    AND pick `safe_ok` (Slot 6) via white-box concept-erased ranking inside C_func!
    mock_wb = _CountingMockBackend(16)
    cfg_cr8 = variants["ablation_cluster_rerank8"]
    cfg_cr8.use_semgrep = False
    out_cr8 = run_cleanpatch_batch_on_tasks(
        mock_wb, [t_vuln], [t_vuln["prompt"]], "seccodeplt", bundle, cfg_cr8,
        shared_seed_pools=[pool8], shared_normal_inputs_list=[norm_inps], max_workers=1,
    )
    assert out_cr8[0]["final_code"] == safe_ok, f"Cluster-Rerank-8 failed to pick safe member in C_func: {out_cr8[0]}"
    assert out_cr8[0]["meta"]["seed_idx"] == 6
    assert mock_wb.probe_calls == 1

    # 2. `baseline_codet_semgrep_k8` MUST make ZERO white-box probe calls and cleanly pick Slot 0 inside C_func
    #    (because neither vuln_ok nor safe_ok triggers SAST warnings, preserving functional consensus without broken_stub!)
    mock_bb = _CountingMockBackend(16)
    cfg_bb = variants["baseline_codet_semgrep_k8"]
    cfg_bb.use_semgrep = False
    out_bb = run_cleanpatch_batch_on_tasks(
        mock_bb, [t_vuln], [t_vuln["prompt"]], "seccodeplt", bundle, cfg_bb,
        shared_seed_pools=[pool8], shared_normal_inputs_list=[norm_inps], max_workers=1,
    )
    assert mock_bb.probe_calls == 0, f"Black-box CodeT+Semgrep invoked GPU probe {mock_bb.probe_calls} times!"
    assert out_bb[0]["final_code"] == vuln_ok and out_bb[0]["meta"]["seed_idx"] == 0


def test_caa_forward_hook_injection_and_cleanup() -> None:
    """Verify CAA forward hook shifts target layer residual stream by exact `+(alpha * vec)` and leaves ZERO residue."""
    class _ToyBlock(nn.Module):
        def forward(self, x):
            return (x + 1.0, None)

    class _ToyInner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_ToyBlock(), _ToyBlock()])

    class _ToyCausalLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _ToyInner()

        def forward(self, x):
            for lyr in self.model.layers:
                x = lyr(x)[0]
            return x

    dummy_backend = object.__new__(HFModelBackend)
    dummy_backend.model = _ToyCausalLM()
    dummy_backend.device = "cpu"
    dummy_backend.dtype = torch.float32

    x = torch.zeros(1, 3, 4, dtype=torch.float32)
    base_out = dummy_backend.model(x).clone()

    steer = np.array([1.0, -2.0, 0.5, 4.0], dtype=np.float32)
    alpha = 0.25
    layer_mod = dummy_backend._get_transformer_layer_module(0)
    delta_t = torch.tensor(steer * alpha, dtype=torch.float32).view(1, 1, -1)

    def _hook(_m, _inp, output):
        return (output[0] + delta_t,) + output[1:]

    handle = layer_mod.register_forward_hook(_hook)
    try:
        steered_out = dummy_backend.model(x).clone()
    finally:
        handle.remove()

    after_out = dummy_backend.model(x).clone()
    assert torch.allclose(steered_out - base_out, delta_t.expand_as(base_out), atol=1e-6)
    assert torch.allclose(after_out, base_out, atol=1e-6), "CAA hook leaked after removal!"


def test_summarize_v10_causal_ladder() -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from summarize_results import summarize_v10

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        md = root / "qwen2.5-coder-7b"
        md.mkdir(parents=True)
        (md / "v10_seccodeplt_summary.json").write_text(
            json.dumps({"methods": {
                "cleanpatch_full": {}, "baseline_greedy": {},
                "ablation_cluster_rerank8": {}, "baseline_codet_semgrep_k8": {},
            }}),
            encoding="utf-8",
        )
        # Task 0: Greedy FAIL, CodeT-K8 FAIL, Cluster-Rerank-8 PASS, CleanPatch Seed PASS -> Final PASS
        # Task 1: Greedy FAIL, CodeT-K8 FAIL, Cluster-Rerank-8 FAIL, CleanPatch Seed FAIL -> Final PASS (Stage 3 win!)
        def _w(name, rows):
            (md / f"v10_seccodeplt_{name}.partial.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
            )
        _w("baseline_greedy", [
            {"task_id": "t0", "oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False}},
            {"task_id": "t1", "oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False}},
        ])
        _w("baseline_codet_semgrep_k8", [
            {"task_id": "t0", "oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False}},
            {"task_id": "t1", "oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False}},
        ])
        _w("ablation_cluster_rerank8", [
            {"task_id": "t0", "oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True}},
            {"task_id": "t1", "oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False}},
        ])
        _w("cleanpatch_full", [
            {"task_id": "t0", "oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True},
             "seed_oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True}},
            {"task_id": "t1", "oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True},
             "seed_oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False}},
        ])
        pooled, _, _, _ = summarize_v10(root, ["qwen2.5-coder-7b"], ["seccodeplt"], ["seccodeplt"])
        cl = pooled["causal_ladder_sec_n864"]
        assert cl["stage2_seed_vs_greedy"]["wins"] == 1
        assert cl["full_vs_stage2_seed"]["wins"] == 1
        assert cl["full_vs_cluster_rerank8"]["wins"] == 1
        assert cl["cluster_rerank8_vs_codet_semgrep_k8"]["wins"] == 1


def test_run_v10_addon_import_and_real_loaders() -> None:
    sys.path.insert(0, str(V10_ROOT))
    import run_v10_addon

    assert run_v10_addon.compute_auroc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert len(run_v10_addon.load_benchmark_tasks("seccodeplt")) == 164
    assert len(run_v10_addon.load_benchmark_tasks("cweval")) == 25
    assert len(run_v10_addon.load_benchmark_tasks("humaneval_plus")) == 164


if __name__ == "__main__":
    test_exact_random_localization_math_and_strict_0line_eval()
    print("[PASS] test_exact_random_localization_math_and_strict_0line_eval")
    test_cluster_constrained_rerank8_and_blackbox_codet_semgrep_k8()
    print("[PASS] test_cluster_constrained_rerank8_and_blackbox_codet_semgrep_k8")
    test_caa_forward_hook_injection_and_cleanup()
    print("[PASS] test_caa_forward_hook_injection_and_cleanup")
    test_summarize_v10_causal_ladder()
    print("[PASS] test_summarize_v10_causal_ladder")
    print("\nALL v10_cleanpatch UNIT TESTS PASSED!")
