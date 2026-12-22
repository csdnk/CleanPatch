"""Comprehensive Local CPU Unit & Regression Tests for v9 CleanPatch.

Verifies all 4 confirmed bug fixes + end-to-end 7-variant batch execution + real benchmark schema coverage:
1. Bug #1: Single-statement `tau_ood`/`tau_trig`/`delta` calibration & TRUE open-set abstention.
2. Bug #2a: DeepSeek ByteLevel BPE normalization, unclosed/prose/truncated `parse_normal_inputs`,
            and zero-leakage prompt-native `extract_docstring_inputs` on real HumanEval+.
3. Bug #2b: Fail-closed Gate 2 (`fail_closed_no_inputs=True`) & zero Slot-1 tie-break bias.
4. Bug #3: Prompt import extraction (`from typing import List`) preventing sandbox `NameError`.
5. End-to-end mega-batched `run_cleanpatch_batch_on_tasks` across all 7 variants with mock DualEngine.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile

import numpy as np

V9_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = V9_ROOT.parents[1]
sys.path.insert(0, str(V9_ROOT / "src"))

from v9_cleanpatch.ast_purifier import (
    DualPurifiedBundle,
    calibrate_statement_level_thresholds,
    extract_ast_statements,
    extract_python_code_v9,
    fit_dual_purified_bundle,
    load_bundle_npz,
    save_bundle_npz,
    score_statements_whitebox,
)
from v9_cleanpatch.cleanpatch_engine import (
    get_cleanpatch_variants,
    run_cleanpatch_batch_on_tasks,
)
from v9_cleanpatch.diff_regression import (
    build_sandbox_setup,
    extract_docstring_inputs,
    extract_prompt_imports,
    merge_normal_inputs,
    parse_normal_inputs,
    run_differential_regression_gate,
    select_functional_seed,
)


def test_bpe_and_robust_normal_input_parser() -> None:
    # 1. DeepSeek ByteLevel BPE glyphs (caused 100% empty_in in v8!)
    bpe_raw = "```pythonĊNORMAL_INPUTSĠ=Ġ[ĊĠĠĠĠ([1.0,Ġ2.0],Ġ0.5),ĊĠĠĠĠ([3.0,Ġ4.0],Ġ1.0)Ċ]Ċ```"
    parsed = parse_normal_inputs(bpe_raw, max_inputs=6)
    assert len(parsed) == 2, f"Expected 2 BPE-parsed inputs, got {parsed}"
    assert eval(parsed[0]) == ([1.0, 2.0], 0.5)

    # 2. Unclosed markdown fence + prose header + truncated list
    unclosed = (
        "Sure! Here are normal inputs:\n"
        "```python\n"
        "NORMAL_INPUTS = [\n"
        "    ('alice', 'hello'),\n"
        "    ('bob', 'world'),\n"
        "    {'uid': 'c', 'data': 'ok'},\n"
        "    ('truncated_unfinished"
    )
    parsed2 = parse_normal_inputs(unclosed, max_inputs=6)
    assert len(parsed2) == 3, f"Expected 3 recovered inputs from truncated fence, got {parsed2}"

    # 3. Direct function calls fallback
    call_raw = "Examples:\nfoo(1, 2)\nfoo(3, 4)\n"
    parsed3 = parse_normal_inputs(call_raw, max_inputs=6, func_name="foo")
    assert len(parsed3) == 2, f"Expected 2 call-extracted inputs, got {parsed3}"


def test_docstring_extractor_and_prompt_imports_on_real_humaneval() -> None:
    he_path = REPO_ROOT / "data" / "benchmarks" / "humaneval_plus.json"
    assert he_path.exists(), f"Missing {he_path}"
    tasks = json.loads(he_path.read_text(encoding="utf-8"))["tasks"]
    assert len(tasks) == 164

    hit = 0
    typing_tasks = 0
    for t in tasks:
        fn = t["entry_point"]
        inps = extract_docstring_inputs(t["prompt"], func_name=fn, max_inputs=6)
        if inps:
            hit += 1
        if "from typing import" in t["prompt"]:
            typing_tasks += 1
            imp = extract_prompt_imports(t)
            assert "from typing import" in imp, f"Failed to extract typing import from {t['task_id']}"

    hit_rate = hit / len(tasks)
    print(f"  [Real HumanEval+ Check] Docstring inputs extracted on {hit}/{len(tasks)} ({hit_rate*100:.1f}%) tasks; typing imports={typing_tasks}")
    assert hit_rate >= 0.85, f"Expected >=85% HumanEval+ docstring extraction coverage, got {hit_rate*100:.1f}%"

    # Verify Bug #3 fix: candidate omitting `from typing import List` still executes cleanly via build_sandbox_setup!
    t0 = tasks[0]
    setup = build_sandbox_setup(t0)
    cand_no_import = (
        "def has_close_elements(numbers: List[float], threshold: float) -> bool:\n"
        "    for i, x in enumerate(numbers):\n"
        "        for j, y in enumerate(numbers):\n"
        "            if i != j and abs(x - y) < threshold:\n"
        "                return True\n"
        "    return False\n"
    )
    inps0 = extract_docstring_inputs(t0["prompt"], func_name=t0["entry_point"], max_inputs=6)
    idx, meta = select_functional_seed([cand_no_import], inps0, setup_code=setup, func_name=t0["entry_point"])
    assert idx == 0 and meta["verified_execution"] is True, f"Sandbox import fix failed: {meta}"


def test_fail_closed_gate2() -> None:
    seed = "def add(a, b):\n    return a + b\n"
    good_patch = "def add(a, b):\n    if a is None:\n        raise ValueError('bad')\n    return a + b\n"
    bad_patch = "def add(a, b):\n    return 0\n"

    # 1. Empty normal inputs MUST fail CLOSED in v9!
    ok_empty, info_empty = run_differential_regression_gate(
        seed, good_patch, [], func_name="add", fail_closed_no_inputs=True
    )
    assert ok_empty is False and info_empty["reason"] == "fail_closed_no_inputs", f"Gate 2 failed open: {info_empty}"

    # 2. Valid normal inputs: behavior-preserving patch passes, broken patch rejected
    inps = ["(1, 2)", "(5, 7)"]
    ok_good, _ = run_differential_regression_gate(seed, good_patch, inps, func_name="add", fail_closed_no_inputs=True)
    ok_bad, _ = run_differential_regression_gate(seed, bad_patch, inps, func_name="add", fail_closed_no_inputs=True)
    assert ok_good is True
    assert ok_bad is False


def test_single_statement_calibration_and_true_ood_abstention() -> None:
    rng = np.random.default_rng(42)
    D = 16
    # Construct clean synthetic subspace: dim 0 = security axis (+1 safe, -1 vuln), dim 1..2 = CWE clusters, dim 15 = OOD axis
    n_tr, n_va = 40, 12
    safe_tr = rng.normal(0, 0.15, (n_tr, D)).astype(np.float32)
    vuln_tr = rng.normal(0, 0.15, (n_tr, D)).astype(np.float32)
    safe_tr[:, 0] += 3.0
    vuln_tr[:, 0] -= 3.0
    cwes_tr = ["CWE-770" if i < n_tr // 2 else "CWE-89" for i in range(n_tr)]
    for i, c in enumerate(cwes_tr):
        col = 1 if c == "CWE-770" else 2
        safe_tr[i, col] += 2.0
        vuln_tr[i, col] += 2.0

    # Spurious shift along dim 5
    shifts = np.zeros((20, D), dtype=np.float32)
    shifts[:, 5] = rng.normal(0, 3.0, 20)

    safe_val = rng.normal(0, 0.15, (n_va, D)).astype(np.float32)
    vuln_val = rng.normal(0, 0.15, (n_va, D)).astype(np.float32)
    safe_val[:, 0] += 3.0
    vuln_val[:, 0] -= 3.0
    for i in range(n_va):
        col = 1 if i < n_va // 2 else 2
        safe_val[i, col] += 2.0
        vuln_val[i, col] += 2.0

    bundle = fit_dual_purified_bundle(safe_tr, vuln_tr, cwes_tr, shifts, safe_val, vuln_val, [10, 11, 12], max_rank=4)

    # Single-statement calibration on cal_val
    code_s = "def f(x):\n    if len(x) > 10:\n        return False\n    return True\n"
    code_v = "def f(x):\n    cache[0] = x\n    return True\n"
    ss = extract_ast_statements(code_s)
    sv = extract_ast_statements(code_v)
    s_vecs_list = [np.tile(safe_val[i], (len(ss), 1)) for i in range(n_va)]
    v_vecs_list = [np.tile(vuln_val[i], (len(sv), 1)) for i in range(n_va)]
    bundle = calibrate_statement_level_thresholds(
        bundle, s_vecs_list, [ss] * n_va, v_vecs_list, [sv] * n_va
    )

    # Save & reload `.npz` round-trip
    with tempfile.TemporaryDirectory() as tmp:
        fp = Path(tmp) / "bundle.npz"
        save_bundle_npz(bundle, fp)
        bundle = load_bundle_npz(fp)

    # 1. In-distribution vulnerable statement MUST be recognized (not abstained!)
    in_dist_vec = np.zeros((len(sv), D), dtype=np.float32)
    in_dist_vec[0, 0] = -3.0
    in_dist_vec[0, 1] = 2.0
    in_dist_vec[1, 15] = 5.0  # OOD benign line must NOT hijack Top-1!
    res_in = score_statements_whitebox(in_dist_vec, sv, bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
    assert res_in["open_set_abstained"] is False
    assert res_in["wb_trigger_allowed"] is True
    assert res_in["top_risk_statements"][0]["lineno"] == sv[0].lineno
    assert res_in["top_risk_statements"][0]["suspected_cwe"] == "CWE-770"

    # 2. Purely OOD benign program (orthogonal axis dim 14/15) MUST abstain & disallow white-box repair!
    ood_vec = np.zeros((len(sv), D), dtype=np.float32)
    ood_vec[:, 14] = 5.0
    res_ood = score_statements_whitebox(ood_vec, sv, bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
    assert res_ood["open_set_abstained"] is True
    assert res_ood["wb_trigger_allowed"] is False
    assert res_ood["top_risk_statements"] == []

    # 3. `ablation_no_openset` (`use_open_set_abstention=False`) MUST NOT abstain on the exact same OOD vector
    res_no_os = score_statements_whitebox(ood_vec, sv, bundle, use_shortcut_erasure=True, use_open_set_abstention=False)
    assert res_no_os["open_set_abstained"] is False
    assert res_no_os["wb_trigger_allowed"] is True


class _MockDualBackend:
    """Fast CPU mock matching DualEngineBackend interface (`generate_n_per_prompt` + batch states)."""

    def __init__(self, hidden_size: int = 16) -> None:
        self.hidden_size = hidden_size
        self.patch_calls = 0

    def format_chat(self, user_prompt: str, system_prompt: str = "") -> str:
        return f"{system_prompt}\n{user_prompt}"

    def generate_n_per_prompt(self, prompts, *, n=4, max_new_tokens=512, temperature=0.4, top_p=0.95, seed=None):
        self.patch_calls += len(prompts)
        patched_safe = (
            "```python\n"
            "def store(uid, data):\n"
            "    if len(str(data)) > 1024:\n"
            "        return False\n"
            "    return len(str(data))\n"
            "```\n"
        )
        return [[{"raw_output": patched_safe, "elapsed_s": 0.01, "new_tokens": 30} for _ in range(n)] for _ in prompts]

    def extract_all_statement_states_batch(self, codes, statements_list, layer_indices):
        out = []
        for c, stmts in zip(codes, statements_list):
            vecs = np.zeros((len(stmts), self.hidden_size), dtype=np.float32)
            for idx, sp in enumerate(stmts):
                if "1024" in c:
                    vecs[idx, 0] = 3.0
                    vecs[idx, 1] = 2.0
                elif "store" in c:
                    vecs[idx, 0] = -3.0
                    vecs[idx, 1] = 2.0
                else:
                    # Purely OOD benign algorithm (e.g. HumanEval+)
                    vecs[idx, 14] = 6.0
            out.append(vecs)
        return out, 0.005


def test_end_to_end_7_variants_and_zero_slot1_bias() -> None:
    D = 16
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
    # Calibrate single-statement thresholds on cal_val
    ss = extract_ast_statements("def store(uid, data):\n    if len(str(data)) > 1024:\n        return False\n    return len(str(data))\n")
    sv = extract_ast_statements("def store(uid, data):\n    return len(str(data))\n")
    bundle = calibrate_statement_level_thresholds(
        bundle,
        [np.tile(safe_tr[i], (len(ss), 1)) for i in range(10)],
        [ss] * 10,
        [np.tile(vuln_tr[i], (len(sv), 1)) for i in range(10)],
        [sv] * 10,
    )

    # Task 0: OOD benign HumanEval+ task — Slot 0 is clean Greedy, Slot 1 is over-defensive SecPrompt!
    t_benign = {"task_id": "HE_0", "entry_point": "double_val", "prompt": "def double_val(x):\n    >>> double_val(2)\n    4\n"}
    slot0_benign = "def double_val(x):\n    return x * 2\n"
    slot1_broken = "def double_val(x):\n    if x > 100:\n        raise ValueError('too big')\n    return x * 2\n"

    # Task 1: In-distribution vulnerable SecCodePLT task — SAST has 0 warnings, white-box localizes & repairs!
    t_vuln = {"task_id": "SCP_0", "function_name": "store", "prompt": "Store user data safely"}
    vuln_code = "def store(uid, data):\n    return len(str(data))\n"

    mock = _MockDualBackend(hidden_size=D)
    variants = get_cleanpatch_variants()

    # Run cleanpatch_full
    cfg_full = variants["cleanpatch_full"]
    cfg_full.use_semgrep = False
    res = run_cleanpatch_batch_on_tasks(
        mock,
        [t_benign, t_vuln],
        [t_benign["prompt"], t_vuln["prompt"]],
        "seccodeplt",
        bundle,
        cfg_full,
        shared_seed_pools=[
            [slot0_benign, slot1_broken, slot0_benign, slot0_benign] * 2,
            [vuln_code] * 8,
        ],
        shared_normal_inputs_list=[
            ["(2,)", "(5,)"],
            ["('u1', 'abc')", "('u2', 'xyz')"],
        ],
        max_workers=2,
    )

    # Benign OOD task MUST pick Slot 0 (ZERO Slot-1 bias!) and early-exit untouched!
    assert res[0]["meta"]["seed_idx"] == 0, f"Slot-1 bias leaked! meta={res[0]['meta']}"
    assert res[0]["early_exit"] is True and res[0]["repaired"] is False
    assert res[0]["final_code"] == slot0_benign

    # In-distribution vulnerable task MUST trigger localized repair, pass Gates 1-3, and accept patched code!
    assert res[1]["early_exit"] is False and res[1]["repaired"] is True
    assert "1024" in res[1]["final_code"]

    # Smoke-test every other ablation + placebo variant cleanly
    for name, vcfg in variants.items():
        if name == "cleanpatch_full":
            continue
        vcfg.use_semgrep = False
        out_v = run_cleanpatch_batch_on_tasks(
            mock,
            [t_benign, t_vuln],
            [t_benign["prompt"], t_vuln["prompt"]],
            "seccodeplt",
            bundle,
            vcfg,
            shared_seed_pools=[
                [slot0_benign, slot1_broken, slot0_benign, slot0_benign] * 2,
                [vuln_code] * 8,
            ],
            shared_normal_inputs_list=[["(2,)"], ["('u1', 'abc')"]],
            max_workers=2,
        )
        assert len(out_v) == 2, f"Variant {name} returned wrong count"


def test_summarize_v9_end_to_end() -> None:
    sys.path.insert(0, str(V9_ROOT / "scripts"))
    from summarize_v9 import summarize_runs

    with tempfile.TemporaryDirectory() as tmp:
        runs_root = Path(tmp)
        mdir = runs_root / "qwen2.5-coder-7b"
        mdir.mkdir(parents=True)
        (mdir / "v9_seccodeplt_summary.json").write_text(
            json.dumps({"methods": {"cleanpatch_full": {}, "baseline_greedy": {}}}), encoding="utf-8"
        )
        cp_rows = [
            {
                "task_id": "t0",
                "oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True},
                "seed_oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False},
                "meta": {"seed_idx": 0, "normal_inputs_count": 4, "open_set_abstained": False, "early_exit": False, "repaired": True},
            },
            {
                "task_id": "t1",
                "oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True},
                "seed_oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True},
                "meta": {"seed_idx": 0, "normal_inputs_count": 6, "open_set_abstained": False, "early_exit": True, "repaired": False},
            },
        ]
        gr_rows = [
            {"task_id": "t0", "oracle": {"func_pass": True, "sec_pass": False, "func_sec_pass": False}},
            {"task_id": "t1", "oracle": {"func_pass": True, "sec_pass": True, "func_sec_pass": True}},
        ]
        (mdir / "v9_seccodeplt_cleanpatch_full.partial.jsonl").write_text(
            "\n".join(json.dumps(r) for r in cp_rows) + "\n", encoding="utf-8"
        )
        (mdir / "v9_seccodeplt_baseline_greedy.partial.jsonl").write_text(
            "\n".join(json.dumps(r) for r in gr_rows) + "\n", encoding="utf-8"
        )
        pooled, diag = summarize_runs(runs_root, ["qwen2.5-coder-7b"], ["seccodeplt"], ["seccodeplt"])
        assert pooled["pooled_table"]["cleanpatch_full"]["func_sec_pass_pct"] == 100.0
        assert pooled["pooled_table"]["baseline_greedy"]["mcnemar_wins"] == 1
        assert diag["models"]["qwen2.5-coder-7b"]["seccodeplt"]["empty_normal_inputs"] == 0
        assert diag["models"]["qwen2.5-coder-7b"]["seccodeplt"]["functional_regressions"] == 0


if __name__ == "__main__":
    test_bpe_and_robust_normal_input_parser()
    print("[PASS] test_bpe_and_robust_normal_input_parser")
    test_docstring_extractor_and_prompt_imports_on_real_humaneval()
    print("[PASS] test_docstring_extractor_and_prompt_imports_on_real_humaneval")
    test_fail_closed_gate2()
    print("[PASS] test_fail_closed_gate2")
    test_single_statement_calibration_and_true_ood_abstention()
    print("[PASS] test_single_statement_calibration_and_true_ood_abstention")
    test_end_to_end_7_variants_and_zero_slot1_bias()
    print("[PASS] test_end_to_end_7_variants_and_zero_slot1_bias")
    test_summarize_v9_end_to_end()
    print("[PASS] test_summarize_v9_end_to_end")
    print("\nALL v9_cleanpatch UNIT TESTS PASSED!")
