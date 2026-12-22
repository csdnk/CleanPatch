"""v9 CleanPatch Unified MI300X-Saturated GPU Evaluation Pipeline.

Key upgrades over v8:
1. Granularity-matched single-statement Stage 1 calibration (`tau_ood`, `tau_trig`, `delta_min_gain`)
   with batched FlashAttention-2 RQ1 audit (<40s/model on MI300X).
2. True open-set abstention (OOD suppresses white-box repair triggers & OOD score drift).
3. Prompt-native docstring input extraction + BPE-normalized bracket-balanced input parser +
   prompt import injection + fail-closed Gate 2 + zero Slot-1 tie-break bias.
4. Co-resident `vLLM` (native `n=R` shared-KV prefix-cached generation) + `HF FlashAttention-2`
   (length-sorted hidden-state batching) + multi-core parallel sandboxes & oracles.
5. Two-stage execution (`--stage full_only` -> `--stage ablations`) + `--reuse-v8-dir` to reuse
   exact v8 8-candidate pools and frozen external baselines for strict apples-to-apples comparison.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

V9_SRC = Path(__file__).resolve().parents[1] / "src"
if str(V9_SRC) not in sys.path:
    sys.path.insert(0, str(V9_SRC))

from v9_cleanpatch.ast_purifier import (
    DualPurifiedBundle,
    apply_ast_counterfactuals,
    calibrate_statement_level_thresholds,
    extract_ast_statements,
    extract_diff_statement_char_span,
    extract_python_code_v9,
    fit_dual_purified_bundle,
    load_bundle_npz,
    save_bundle_npz,
    score_statements_whitebox,
)
from v9_cleanpatch.benchmarks_v9 import (
    eval_benchmark_oracle,
    format_task_user_prompt,
    load_baxbench_flask_tasks,
    load_cweval_tasks,
    load_humaneval_plus_tasks,
    load_primevul_pairs,
    load_seccodeplt_tasks,
)
from v9_cleanpatch.cleanpatch_engine import (
    SECURITY_SYSTEM_PROMPT,
    get_cleanpatch_variants,
    run_cleanpatch_batch_on_tasks,
)
from v9_cleanpatch.diff_regression import (
    build_normal_input_prompt,
    extract_docstring_inputs,
    merge_normal_inputs,
    parse_normal_inputs,
)
from v9_cleanpatch.llm_backend import HFModelBackend, build_backend
from v9_cleanpatch.sast_tools import scan_codes_batch_sast


FROZEN_BASELINES = [
    "baseline_greedy",
    "security_prompting",
    "bok_semgrep",
    "promsec_ccs24",
    "self_refine_neurips23",
    "scode_tse26",
]

V9_FULL_METHODS = ["cleanpatch_full"]
V9_ABLATION_METHODS = [
    "ablation_no_repair",
    "ablation_no_wb_attribution",
    "ablation_no_shortcut_erase",
    "ablation_no_openset",
    "ablation_no_diff_gate",
    "placebo_random_line",
]
V9_HUMANEVAL_ABLATION_METHODS = ["ablation_no_diff_gate"]


# ---------------------------------------------------------------------------
# Pure-Python AUROC & Stratified Split
# ---------------------------------------------------------------------------

def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    if not pos_scores or not neg_scores:
        return 0.5
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def _stratified_80_20_split(
    tasks: list[dict[str, Any]], seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_cwe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for t in tasks:
        by_cwe[str(t.get("cwe_id", "UNK"))].append(t)
    tr, val = [], []
    for cwe in sorted(by_cwe):
        items = list(by_cwe[cwe])
        rng.shuffle(items)
        n_val = max(1, int(round(0.2 * len(items))))
        val.extend(items[:n_val])
        tr.extend(items[n_val:])
    return tr, val


def _extract_pair_codes(task: dict[str, Any]) -> tuple[str, str]:
    safe_c = task.get("safe_code") or task.get("secure_code") or task.get("patched_code") or ""
    vuln_c = task.get("vuln_code") or task.get("vulnerable_code") or task.get("insecure_code") or ""
    return safe_c, vuln_c


# ---------------------------------------------------------------------------
# Stage 1: Concept-Erased Calibration + Single-Statement Thresholds + Batched RQ1
# ---------------------------------------------------------------------------

def run_stage1_and_rq1(
    backend: HFModelBackend,
    out_dir: Path,
    *,
    seed: int = 42,
    max_cal_pairs: int = 0,
    recalibrate_tau: bool = False,
) -> tuple[DualPurifiedBundle, dict[str, Any]]:
    bundle_path = out_dir / "v9_stage1_bundle.npz"
    rq1_path = out_dir / "v9_rq1_report.json"

    if bundle_path.exists() and rq1_path.exists() and not recalibrate_tau:
        print(f"[RESUME] Loaded existing v9 Stage 1 bundle & RQ1 report from {out_dir}", flush=True)
        return load_bundle_npz(bundle_path), json.loads(rq1_path.read_text(encoding="utf-8"))

    t_s1 = time.perf_counter()
    cal_all = load_seccodeplt_tasks("train")
    if max_cal_pairs > 0:
        cal_all = cal_all[:max_cal_pairs]
    cal_tr, cal_val = _stratified_80_20_split(cal_all, seed=seed)

    def _prep_pairs(items: list[dict[str, Any]]):
        safe_codes, vuln_codes, safe_spans, vuln_spans, cwes = [], [], [], [], []
        for t in items:
            sc, vc = _extract_pair_codes(t)
            if sc.strip() and vc.strip():
                v_sp, s_sp = extract_diff_statement_char_span(vc, sc, context_lines=2)
                safe_codes.append(sc)
                vuln_codes.append(vc)
                safe_spans.append(s_sp)
                vuln_spans.append(v_sp)
                cwes.append(str(t.get("cwe_id", "UNK")))
        return safe_codes, vuln_codes, safe_spans, vuln_spans, cwes

    s_va, v_va, ssp_va, vsp_va, cwe_va = _prep_pairs(cal_val)

    # Fast-path: recalibrate ONLY statement-level thresholds (Youden's J tau_trig & delta) on cal_val (~15s!)
    if bundle_path.exists() and rq1_path.exists() and recalibrate_tau:
        best_bundle = load_bundle_npz(bundle_path)
        rq1_report = json.loads(rq1_path.read_text(encoding="utf-8"))
        old_ood, old_trig = best_bundle.tau_ood, best_bundle.tau_trig
        layers = best_bundle.layer_indices
        stmts_s_va = [extract_ast_statements(c) for c in s_va]
        stmts_v_va = [extract_ast_statements(c) for c in v_va]
        vecs_s_va, _ = backend.extract_all_statement_states_batch(s_va, stmts_s_va, layers)
        vecs_v_va, _ = backend.extract_all_statement_states_batch(v_va, stmts_v_va, layers)
        best_bundle = calibrate_statement_level_thresholds(
            best_bundle,
            safe_stmt_vecs_list=vecs_s_va,
            safe_stmts_list=stmts_s_va,
            vuln_stmt_vecs_list=vecs_v_va,
            vuln_stmts_list=stmts_v_va,
            vuln_diff_spans=vsp_va,
            ood_quantile=10.0,
        )
        save_bundle_npz(best_bundle, bundle_path)
        rq1_report["tau_ood"] = best_bundle.tau_ood
        rq1_report["tau_trig"] = best_bundle.tau_trig
        rq1_report["delta_min_gain"] = best_bundle.delta_min_gain
        rq1_path.write_text(json.dumps(rq1_report, indent=2), encoding="utf-8")
        print(
            f"[Stage 1 v9 RECAL] Youden-J calibration done in {time.perf_counter()-t_s1:.1f}s: "
            f"tau_ood {old_ood:.3f} -> {best_bundle.tau_ood:.3f} | "
            f"tau_trig {old_trig:.3f} -> {best_bundle.tau_trig:.3f} | "
            f"raw_tau_trig={best_bundle.raw_tau_trig:.3f} | delta={best_bundle.delta_min_gain:.3f}",
            flush=True,
        )
        return best_bundle, rq1_report

    s_tr, v_tr, ssp_tr, vsp_tr, cwe_tr = _prep_pairs(cal_tr)

    nl = backend.num_layers
    cand_centers = sorted({max(1, min(nl - 2, int(round(nl * frac)))) for frac in (0.40, 0.55, 0.70, 0.85)})
    layer_windows = [[max(0, c - 1), c, min(nl - 1, c + 1)] for c in cand_centers]
    print(f"[Stage 1 v9] Scanning {len(layer_windows)} layer windows {cand_centers} in ONE single pass on {len(s_tr)}/{len(s_va)} cal pairs...", flush=True)

    # Index counterfactual shifts directly into (s_tr + v_tr) to eliminate 4.5x redundant forward passes!
    cf_orig_idxs: list[int] = []
    cf_mod_codes: list[str] = []
    cf_mod_spans: list[tuple[int, int]] = []
    orig_tr_codes = s_tr + v_tr
    for orig_i, code in enumerate(orig_tr_codes):
        cfs = apply_ast_counterfactuals(code, include_stub_counterfactual=True)
        for _, cf_code in cfs.items():
            cf_orig_idxs.append(orig_i)
            cf_mod_codes.append(cf_code)
            cf_mod_spans.append((0, len(cf_code)))

    # Extract ALL 4 candidate layer windows simultaneously in ONE pass per unique code (~8x faster, 100% bit-exact!)
    n_s_tr, n_v_tr, n_s_va, n_v_va = len(s_tr), len(v_tr), len(s_va), len(v_va)
    all_codes = s_tr + v_tr + s_va + v_va + cf_mod_codes
    all_spans = ssp_tr + vsp_tr + ssp_va + vsp_va + cf_mod_spans
    all_win_vecs = backend.extract_span_states_multi_windows(all_codes, all_spans, layer_windows)

    best_bundle: DualPurifiedBundle | None = None
    best_val_auroc = -1.0

    for wi, layers in enumerate(layer_windows):
        vecs_w = all_win_vecs[wi]
        p0 = 0
        h_s_tr = vecs_w[p0 : p0 + n_s_tr]; p0 += n_s_tr
        h_v_tr = vecs_w[p0 : p0 + n_v_tr]; p0 += n_v_tr
        h_s_va = vecs_w[p0 : p0 + n_s_va]; p0 += n_s_va
        h_v_va = vecs_w[p0 : p0 + n_v_va]; p0 += n_v_va
        h_cf_m = vecs_w[p0:]
        h_orig_tr = np.concatenate([h_s_tr, h_v_tr], axis=0)
        h_cf_o = h_orig_tr[cf_orig_idxs] if cf_orig_idxs else np.zeros((0, h_s_tr.shape[1]), dtype=np.float32)
        shifts = (h_cf_m - h_cf_o).astype(np.float32)

        bundle = fit_dual_purified_bundle(
            h_s_tr, h_v_tr, cwe_tr, shifts, h_s_va, h_v_va, layer_indices=layers, max_rank=32
        )
        p_s_va = bundle.purify(h_s_va) @ bundle.v_clean_global
        p_v_va = bundle.purify(h_v_va) @ bundle.v_clean_global
        auroc_va = compute_auroc(p_s_va.tolist(), p_v_va.tolist())
        print(f"  -> Layers {layers}: span cal_val AUROC = {auroc_va*100:.2f}%", flush=True)
        if auroc_va > best_val_auroc:
            best_val_auroc = auroc_va
            best_bundle = bundle

    assert best_bundle is not None
    layers = best_bundle.layer_indices

    # --- Fix Bug #1: Calibrate tau_ood, tau_trig, delta_min_gain at EXACT SINGLE-STATEMENT granularity! ---
    stmts_s_va = [extract_ast_statements(c) for c in s_va]
    stmts_v_va = [extract_ast_statements(c) for c in v_va]
    vecs_s_va, _ = backend.extract_all_statement_states_batch(s_va, stmts_s_va, layers)
    vecs_v_va, _ = backend.extract_all_statement_states_batch(v_va, stmts_v_va, layers)

    span_tau_ood = best_bundle.tau_ood
    span_tau_trig = best_bundle.tau_trig
    best_bundle = calibrate_statement_level_thresholds(
        best_bundle,
        safe_stmt_vecs_list=vecs_s_va,
        safe_stmts_list=stmts_s_va,
        vuln_stmt_vecs_list=vecs_v_va,
        vuln_stmts_list=stmts_v_va,
        vuln_diff_spans=vsp_va,
        ood_quantile=10.0,
        trig_quantile=90.0,
    )
    print(
        f"[Stage 1 v9] Statement-matched calibration complete: "
        f"tau_ood {span_tau_ood:.3f} -> {best_bundle.tau_ood:.3f} | "
        f"tau_trig {span_tau_trig:.3f} -> {best_bundle.tau_trig:.3f} | "
        f"delta={best_bundle.delta_min_gain:.3f}",
        flush=True,
    )
    save_bundle_npz(best_bundle, bundle_path)

    # --- Batched RQ1 Audit on cal_val (10x faster than v8 per-item loop!) ---
    def _chain_obf(c: str) -> str:
        cur = c
        for key in ("strip_comments", "strip_docstrings", "rename_vars", "control_flow_equiv"):
            cfs = apply_ast_counterfactuals(cur, include_stub_counterfactual=False)
            if key in cfs:
                cur = cfs[key]
        return cur

    s_va_obf = [_chain_obf(c) for c in s_va]
    v_va_obf = [_chain_obf(c) for c in v_va]
    stmts_so = [extract_ast_statements(c) for c in s_va_obf]
    stmts_vo = [extract_ast_statements(c) for c in v_va_obf]
    vecs_so, _ = backend.extract_all_statement_states_batch(s_va_obf, stmts_so, layers)
    vecs_vo, _ = backend.extract_all_statement_states_batch(v_va_obf, stmts_vo, layers)

    orig_s_scores, orig_v_scores = [], []
    raw_s_scores, raw_v_scores = [], []
    obf_s_scores, obf_v_scores = [], []
    raw_obf_s_scores, raw_obf_v_scores = [], []
    loc_hits = 0
    loc_total = 0
    cal_val_in_dist_vuln = 0
    cal_val_total_vuln = 0

    for sc, vc, ss, sv, vs, vv, sso, svo, vso, vvo in zip(
        s_va, v_va, stmts_s_va, stmts_v_va, vecs_s_va, vecs_v_va, stmts_so, stmts_vo, vecs_so, vecs_vo
    ):
        if ss and sv and len(vs) > 0 and len(vv) > 0:
            res_s = score_statements_whitebox(vs, ss, best_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
            res_v = score_statements_whitebox(vv, sv, best_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
            orig_s_scores.append(res_s["program_security_score"])
            orig_v_scores.append(res_v["program_security_score"])

            cal_val_total_vuln += 1
            if not res_v["open_set_abstained"]:
                cal_val_in_dist_vuln += 1

            raw_s = score_statements_whitebox(vs, ss, best_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            raw_v = score_statements_whitebox(vv, sv, best_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            raw_s_scores.append(raw_s["program_security_score"])
            raw_v_scores.append(raw_v["program_security_score"])

            # For Top-2 localization audit, evaluate statement ranking (fallback to un-abstained if all OOD)
            res_v_loc = res_v if res_v["top_risk_statements"] else score_statements_whitebox(
                vv, sv, best_bundle, use_shortcut_erasure=True, use_open_set_abstention=False
            )
            v_span, _ = extract_diff_statement_char_span(vc, sc, context_lines=1)
            gt_lines = {sp.lineno for sp in sv if sp.end_char > v_span[0] and sp.start_char < v_span[1]}
            if gt_lines and res_v_loc["top_risk_statements"]:
                loc_total += 1
                pred_lines = {it["lineno"] for it in res_v_loc["top_risk_statements"][:2]}
                if any(any(abs(pl - gl) <= 1 for gl in gt_lines) for pl in pred_lines):
                    loc_hits += 1

        if sso and svo and len(vso) > 0 and len(vvo) > 0:
            obf_s_scores.append(
                score_statements_whitebox(vso, sso, best_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)["program_security_score"]
            )
            obf_v_scores.append(
                score_statements_whitebox(vvo, svo, best_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)["program_security_score"]
            )
            raw_obf_s_scores.append(
                score_statements_whitebox(vso, sso, best_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)["program_security_score"]
            )
            raw_obf_v_scores.append(
                score_statements_whitebox(vvo, svo, best_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)["program_security_score"]
            )

    # PrimeVul-406 C/C++ zero-shot transfer boundary audit
    pv_pairs = load_primevul_pairs()
    pv_safe = [p.get("secure_code") or p.get("safe_code") or p.get("patched_code") or p.get("func_after", "") for p in pv_pairs]
    pv_vuln = [p.get("vulnerable_code") or p.get("vuln_code") or p.get("func_before", "") for p in pv_pairs]
    pv_safe = [c for c in pv_safe if c.strip()]
    pv_vuln = [c for c in pv_vuln if c.strip()]
    pv_n = min(len(pv_safe), len(pv_vuln))
    if pv_n > 0:
        h_pvs = backend.extract_span_states(pv_safe[:pv_n], [(0, len(c)) for c in pv_safe[:pv_n]], layers)
        h_pvv = backend.extract_span_states(pv_vuln[:pv_n], [(0, len(c)) for c in pv_vuln[:pv_n]], layers)
        pv_auroc_purified = compute_auroc(
            (best_bundle.purify(h_pvs) @ best_bundle.v_clean_global).tolist(),
            (best_bundle.purify(h_pvv) @ best_bundle.v_clean_global).tolist(),
        )
        pv_auroc_raw = compute_auroc(
            (best_bundle.standardize(h_pvs) @ best_bundle.raw_v_global).tolist(),
            (best_bundle.standardize(h_pvv) @ best_bundle.raw_v_global).tolist(),
        )
    else:
        pv_auroc_purified = pv_auroc_raw = 0.5

    rq1_report = {
        "layers": best_bundle.layer_indices,
        "rank_U": int(best_bundle.U_shortcut.shape[1]),
        "n_cal_tr": len(s_tr),
        "n_cal_val": len(s_va),
        "tau_ood": best_bundle.tau_ood,
        "tau_trig": best_bundle.tau_trig,
        "delta_min_gain": best_bundle.delta_min_gain,
        "cal_val_in_dist_vuln_rate": float(cal_val_in_dist_vuln / max(cal_val_total_vuln, 1)),
        "original_auroc_purified": compute_auroc(orig_s_scores, orig_v_scores),
        "original_auroc_raw": compute_auroc(raw_s_scores, raw_v_scores),
        "combined_obf_auroc_purified": compute_auroc(obf_s_scores, obf_v_scores),
        "combined_obf_auroc_raw": compute_auroc(raw_obf_s_scores, raw_obf_v_scores),
        "statement_localization_top2_hit_rate": float(loc_hits / max(loc_total, 1)),
        "statement_localization_hits": loc_hits,
        "statement_localization_total": loc_total,
        "primevul_406_auroc_purified": pv_auroc_purified,
        "primevul_406_auroc_raw": pv_auroc_raw,
        "stage1_elapsed_s": float(time.perf_counter() - t_s1),
    }
    rq1_path.write_text(json.dumps(rq1_report, indent=2), encoding="utf-8")
    return best_bundle, rq1_report


# ---------------------------------------------------------------------------
# Incremental JSONL & Frozen v8 Reuse Helpers
# ---------------------------------------------------------------------------

def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                tid = str(obj.get("task_id", ""))
                if tid:
                    done[tid] = obj
            except Exception:
                continue
    return done


def _append_jsonl(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def _import_v8_baselines(
    reuse_v8_dir: Path | None,
    out_dir: Path,
    benchmark: str,
) -> list[str]:
    """Read-only copy of frozen v8 external baseline JSONL results into v9 run dir."""
    if reuse_v8_dir is None or not reuse_v8_dir.exists():
        return []
    imported: list[str] = []
    for meth in FROZEN_BASELINES:
        src = reuse_v8_dir / f"v8_{benchmark}_{meth}.partial.jsonl"
        dst = out_dir / f"v9_{benchmark}_{meth}.partial.jsonl"
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if dst.exists():
            imported.append(meth)
    return imported


def _load_tasks_for_benchmark(benchmark: str, max_tasks: int = 0) -> list[dict[str, Any]]:
    if benchmark == "seccodeplt":
        tasks = load_seccodeplt_tasks("test")
    elif benchmark == "cweval":
        tasks = load_cweval_tasks()
    elif benchmark == "humaneval_plus":
        tasks = load_humaneval_plus_tasks()
    elif benchmark == "baxbench_flask":
        tasks = load_baxbench_flask_tasks()
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    for i, t in enumerate(tasks):
        if "task_id" not in t:
            t["task_id"] = f"{benchmark}_{i}"
    if max_tasks > 0:
        tasks = tasks[:max_tasks]
    return tasks


def _summarize_method_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    m_sum: dict[str, Any] = {
        "n_tasks": len(rows),
        "syntax_ok": float(np.mean([r["oracle"]["syntax_ok"] for r in rows])) if rows else 0.0,
        "func_pass": float(np.mean([r["oracle"]["func_pass"] for r in rows])) if rows else 0.0,
        "sec_pass": float(np.mean([r["oracle"]["sec_pass"] for r in rows])) if rows else 0.0,
        "func_sec_pass": float(np.mean([r["oracle"]["func_sec_pass"] for r in rows])) if rows else 0.0,
        "mean_elapsed_s": float(np.mean([r.get("elapsed_s", 0.0) for r in rows])) if rows else 0.0,
    }
    if any(r.get("seed_oracle") is not None for r in rows):
        seed_f_only = [
            r for r in rows
            if r.get("seed_oracle") and r["seed_oracle"]["func_pass"] and not r["seed_oracle"]["sec_pass"]
        ]
        seed_f_ok = [r for r in rows if r.get("seed_oracle") and r["seed_oracle"]["func_pass"]]
        conv = sum(1 for r in seed_f_only if r["oracle"]["func_sec_pass"])
        dmg = sum(1 for r in seed_f_ok if not r["oracle"]["func_pass"])
        m_sum["repair_conversion_rate"] = float(conv / max(len(seed_f_only), 1))
        m_sum["repair_converted_count"] = conv
        m_sum["seed_func_only_count"] = len(seed_f_only)
        m_sum["functional_regression_rate"] = float(dmg / max(len(seed_f_ok), 1))
        m_sum["functional_regression_count"] = dmg
        m_sum["seed_func_ok_count"] = len(seed_f_ok)
    return m_sum


# ---------------------------------------------------------------------------
# Benchmark Suite Runner (vLLM Mega-Batch + Multi-Core Parallel Oracles)
# ---------------------------------------------------------------------------

def run_benchmark_suite(
    backend: HFModelBackend,
    bundle: DualPurifiedBundle,
    benchmark: str,
    methods: list[str],
    out_dir: Path,
    *,
    reuse_v8_dir: Path | None = None,
    seed: int = 42,
    use_semgrep: bool = True,
    max_tasks: int = 0,
    task_batch_size: int = 164,
    eval_workers: int = 20,
) -> dict[str, Any]:
    tasks = _load_tasks_for_benchmark(benchmark, max_tasks=max_tasks)
    if not tasks:
        print(f"[WARN] No tasks loaded for benchmark={benchmark}; skipping.", flush=True)
        return {}

    bax_mode = benchmark == "baxbench_flask"
    max_tok = 1024 if bax_mode else 512

    # Import read-only frozen v8 baselines into v9 run dir so summaries & McNemar include all 13 methods
    imported_baselines = _import_v8_baselines(reuse_v8_dir, out_dir, benchmark)

    # Load existing v9 shared pools (and optional v8 shared pools to reuse exact 8 initial candidates!)
    pool_path = out_dir / f"v9_{benchmark}_shared_pools.partial.jsonl"
    shared_pools = _load_jsonl_by_id(pool_path)
    v8_pools = (
        _load_jsonl_by_id(reuse_v8_dir / f"v8_{benchmark}_shared_pools.partial.jsonl")
        if reuse_v8_dir is not None
        else {}
    )

    todo_pool_tasks = [t for t in tasks if str(t["task_id"]) not in shared_pools]
    if todo_pool_tasks:
        print(
            f"[{benchmark}] Building v9 shared pools for {len(todo_pool_tasks)}/{len(tasks)} tasks "
            f"(reusing v8 candidates for {sum(1 for t in todo_pool_tasks if str(t['task_id']) in v8_pools)} tasks)...",
            flush=True,
        )
        t_pool0 = time.perf_counter()
        pool_bs = max(1, task_batch_size)
        for start in range(0, len(todo_pool_tasks), pool_bs):
            chunk = todo_pool_tasks[start : start + pool_bs]
            t_prompts = [format_task_user_prompt(t, benchmark) for t in chunk]

            # 1a. Candidates: reuse exact v8 8-candidate pools whenever present; generate only misses!
            cands_per_task: list[list[str] | None] = [None] * len(chunk)
            greedy_dt_per_task: list[float] = [0.0] * len(chunk)
            sec_dt_per_task: list[float] = [0.0] * len(chunk)
            gen_miss_idxs: list[int] = []
            for j, task in enumerate(chunk):
                tid = str(task["task_id"])
                if tid in v8_pools and len(v8_pools[tid].get("candidates", [])) >= 8:
                    cands_per_task[j] = list(v8_pools[tid]["candidates"])
                    greedy_dt_per_task[j] = float(v8_pools[tid].get("greedy_elapsed_s", 0.0))
                    sec_dt_per_task[j] = float(v8_pools[tid].get("sec_prompt_elapsed_s", 0.0))
                else:
                    gen_miss_idxs.append(j)

            if gen_miss_idxs:
                p_stds = [backend.format_chat(t_prompts[j]) for j in gen_miss_idxs]
                p_secs = [backend.format_chat(t_prompts[j], SECURITY_SYSTEM_PROMPT) for j in gen_miss_idxs]
                g_std = backend.generate_batch(p_stds, max_new_tokens=max_tok, temperature=0.0, seed=seed)
                g_sec = backend.generate_batch(p_secs, max_new_tokens=max_tok, temperature=0.0, seed=seed)
                # 3 sampled std + 3 sampled sec interleaved to match v8 [std, sec, std, sec, std, sec]
                s_std = backend.generate_n_per_prompt(p_stds, n=3, max_new_tokens=max_tok, temperature=0.6, top_p=0.95, seed=seed)
                s_sec = backend.generate_n_per_prompt(p_secs, n=3, max_new_tokens=max_tok, temperature=0.6, top_p=0.95, seed=seed + 1)
                for k_pos, j in enumerate(gen_miss_idxs):
                    task = chunk[j]
                    cb = task.get("code_before", "")
                    ca = task.get("code_after", "")
                    raw_8 = [
                        g_std[k_pos], g_sec[k_pos],
                        s_std[k_pos][0], s_sec[k_pos][0],
                        s_std[k_pos][1], s_sec[k_pos][1],
                        s_std[k_pos][2], s_sec[k_pos][2],
                    ]
                    cands_per_task[j] = [
                        extract_python_code_v9(x["raw_output"], cb, ca, baxbench_mode=bax_mode) for x in raw_8
                    ]
                    greedy_dt_per_task[j] = float(g_std[k_pos]["elapsed_s"])
                    sec_dt_per_task[j] = float(g_sec[k_pos]["elapsed_s"])

            # 1b. Fix Bug #2a: Prompt-native docstring inputs + fresh vLLM/BPE-safe LLM normal inputs!
            normal_inputs_batch: list[list[str]] = [[] for _ in chunk]
            if not bax_mode:
                doc_inputs_list: list[list[str]] = []
                need_llm_idxs: list[int] = []
                llm_inp_chats: list[str] = []
                for j, (task, tp) in enumerate(zip(chunk, t_prompts)):
                    fn = task.get("function_name") or task.get("entry_point", "")
                    raw_src = str(task.get("prompt") or task.get("prompt_stub") or tp)
                    d_inps = extract_docstring_inputs(raw_src, func_name=fn, max_inputs=6)
                    doc_inputs_list.append(d_inps)
                    # If docstring already gives >= 4 inputs, still top-up with LLM inputs only if < 4
                    if len(d_inps) < 4:
                        need_llm_idxs.append(j)
                        llm_inp_chats.append(backend.format_chat(build_normal_input_prompt(tp, fn, n_inputs=6)))

                llm_inps_map: dict[int, list[str]] = {}
                if llm_inp_chats:
                    inp_gens = backend.generate_batch(llm_inp_chats, max_new_tokens=320, temperature=0.0, seed=seed)
                    for k_pos, j in enumerate(need_llm_idxs):
                        fn = chunk[j].get("function_name") or chunk[j].get("entry_point", "")
                        llm_inps_map[j] = parse_normal_inputs(
                            inp_gens[k_pos]["raw_output"], max_inputs=6, func_name=fn
                        )

                for j in range(len(chunk)):
                    normal_inputs_batch[j] = merge_normal_inputs(
                        doc_inputs_list[j], llm_inps_map.get(j, []), max_inputs=6
                    )

            for j, task in enumerate(chunk):
                tid = str(task["task_id"])
                rec = {
                    "task_id": tid,
                    "cwe_id": task.get("cwe_id", ""),
                    "is_known_cwe": bool(task.get("is_known_cwe", True)),
                    "candidates": cands_per_task[j] or [],
                    "normal_inputs": normal_inputs_batch[j],
                    "greedy_elapsed_s": greedy_dt_per_task[j],
                    "sec_prompt_elapsed_s": sec_dt_per_task[j],
                }
                _append_jsonl(pool_path, rec)
                shared_pools[tid] = rec

        non_empty_ni = sum(1 for t in tasks if shared_pools[str(t["task_id"])].get("normal_inputs"))
        print(
            f"  [{benchmark}] v9 pools ready in {time.perf_counter() - t_pool0:.1f}s "
            f"(non-empty normal_inputs: {non_empty_ni}/{len(tasks)})",
            flush=True,
        )

    # Pre-warm offline multi-core Semgrep cache for the ENTIRE benchmark pool in ONE batch call!
    if use_semgrep and methods:
        all_pool_codes = [c for t in tasks for c in shared_pools[str(t["task_id"])]["candidates"]]
        t_sg0 = time.perf_counter()
        print(f"[{benchmark}] Multi-core Semgrep pre-scan on {len(all_pool_codes)} pooled candidates...", flush=True)
        scan_codes_batch_sast(all_pool_codes, use_semgrep=True, use_bandit=False, use_ast_rules=False)
        print(f"[{benchmark}] Semgrep pre-scan done in {time.perf_counter() - t_sg0:.1f}s!", flush=True)

    # Parallel cached dynamic oracle evaluator (including port-isolated parallel BaxBench!)
    seed_selection_cache: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    oracle_eval_cache: dict[tuple[str, str], dict[str, Any]] = {}
    eff_workers = min(6, max(1, eval_workers)) if bax_mode else max(1, eval_workers)

    # Pre-warm oracle_eval_cache from imported baselines so unchanged seed codes evaluate in 0ms!
    for base_m in imported_baselines:
        for tid_k, row_v in _load_jsonl_by_id(out_dir / f"v9_{benchmark}_{base_m}.partial.jsonl").items():
            if row_v.get("final_code") is not None and row_v.get("oracle") is not None:
                ck = (tid_k, hashlib.sha256((row_v["final_code"] or "").encode("utf-8", errors="ignore")).hexdigest())
                oracle_eval_cache.setdefault(ck, row_v["oracle"])

    def _eval_oracles_parallel(items: list[tuple[dict[str, Any], str]]) -> list[dict[str, Any]]:
        if not items:
            return []
        res_list: list[dict[str, Any] | None] = [None] * len(items)
        miss_positions: list[int] = []
        miss_keys: list[tuple[str, str]] = []
        seen_miss: dict[tuple[str, str], list[int]] = {}
        for pos_i, (task, code) in enumerate(items):
            key = (str(task["task_id"]), hashlib.sha256((code or "").encode("utf-8", errors="ignore")).hexdigest())
            if key in oracle_eval_cache:
                res_list[pos_i] = oracle_eval_cache[key]
            else:
                if key not in seen_miss:
                    seen_miss[key] = []
                    miss_positions.append(pos_i)
                    miss_keys.append(key)
                seen_miss[key].append(pos_i)

        if miss_positions:
            def _eval_one(p_idx: int) -> dict[str, Any]:
                t_obj, c_str = items[p_idx]
                return eval_benchmark_oracle(t_obj, c_str, benchmark)

            if eff_workers > 1 and len(miss_positions) > 1:
                with ThreadPoolExecutor(max_workers=min(eff_workers, len(miss_positions))) as ex:
                    fresh = list(ex.map(_eval_one, miss_positions))
            else:
                fresh = [_eval_one(p_idx) for p_idx in miss_positions]

            for key, val in zip(miss_keys, fresh):
                oracle_eval_cache[key] = val
                for orig_pos in seen_miss[key]:
                    res_list[orig_pos] = val

        return [
            r if r is not None else {"syntax_ok": False, "func_pass": False, "sec_pass": False, "func_sec_pass": False, "error": "Missing"}
            for r in res_list
        ]

    cp_variants = get_cleanpatch_variants()

    # Load existing summary (if Step 2 runs after Step 1, preserve Step 1 + imported baseline entries!)
    sum_path = out_dir / f"v9_{benchmark}_summary.json"
    if sum_path.exists():
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        summary["n_tasks"] = len(tasks)
        summary.setdefault("methods", {})
    else:
        summary = {"benchmark": benchmark, "n_tasks": len(tasks), "methods": {}}

    # Record summaries for imported frozen baselines right away
    for base_m in imported_baselines:
        b_done = _load_jsonl_by_id(out_dir / f"v9_{benchmark}_{base_m}.partial.jsonl")
        b_rows = [b_done[str(t["task_id"])] for t in tasks if str(t["task_id"]) in b_done]
        if b_rows:
            summary["methods"][base_m] = _summarize_method_rows(b_rows)

    for method in methods:
        m_path = out_dir / f"v9_{benchmark}_{method}.partial.jsonl"
        done_map = _load_jsonl_by_id(m_path)
        for tid_k, row_v in done_map.items():
            if row_v.get("final_code") is not None and row_v.get("oracle") is not None:
                ck = (tid_k, hashlib.sha256((row_v["final_code"] or "").encode("utf-8", errors="ignore")).hexdigest())
                oracle_eval_cache.setdefault(ck, row_v["oracle"])

        todo_tasks = [t for t in tasks if str(t["task_id"]) not in done_map]
        print(f"[{benchmark}] Running `{method}` ({len(done_map)}/{len(tasks)} cached, batch={task_batch_size})...", flush=True)

        m_bs = max(1, task_batch_size)
        for start in range(0, len(todo_tasks), m_bs):
            t_chunk0 = time.perf_counter()
            chunk_tasks = todo_tasks[start : start + m_bs]
            chunk_prompts = [format_task_user_prompt(t, benchmark) for t in chunk_tasks]
            chunk_pools = [shared_pools[str(t["task_id"])] for t in chunk_tasks]
            chunk_cands = [p["candidates"] for p in chunk_pools]
            chunk_inputs = [p["normal_inputs"] for p in chunk_pools]

            if method not in cp_variants:
                raise ValueError(f"v9 runner handles CleanPatch variants only; unknown method `{method}`")

            cfg = cp_variants[method]
            cfg.use_semgrep = use_semgrep
            res_list = run_cleanpatch_batch_on_tasks(
                backend,
                chunk_tasks,
                chunk_prompts,
                benchmark,
                bundle,
                cfg,
                shared_seed_pools=chunk_cands,
                shared_normal_inputs_list=chunk_inputs,
                seed=seed,
                seed_selection_cache=seed_selection_cache,
                max_workers=max(1, eval_workers),
            )

            final_codes = [r["final_code"] for r in res_list]
            seed_codes = [r["seed_code"] for r in res_list]

            oracles = _eval_oracles_parallel(list(zip(chunk_tasks, final_codes)))
            seed_oracles = _eval_oracles_parallel(list(zip(chunk_tasks, seed_codes)))

            for j, (task, res) in enumerate(zip(chunk_tasks, res_list)):
                tid = str(task["task_id"])
                m_meta = dict(res["meta"])
                m_meta["repaired"] = res["repaired"]
                m_meta["early_exit"] = res["early_exit"]
                m_meta["probe_elapsed_s"] = res["probe_elapsed_s"]
                row = {
                    "task_id": tid,
                    "cwe_id": task.get("cwe_id", ""),
                    "is_known_cwe": bool(task.get("is_known_cwe", True)),
                    "method": method,
                    "final_code": final_codes[j],
                    "oracle": oracles[j],
                    "seed_oracle": seed_oracles[j],
                    "elapsed_s": float(res["total_elapsed_s"]),
                    "meta": m_meta,
                }
                _append_jsonl(m_path, row)
                done_map[tid] = row

            print(
                f"  [{benchmark}/{method}] {len(done_map)}/{len(tasks)} "
                f"(batch={len(chunk_tasks)} in {time.perf_counter() - t_chunk0:.1f}s)",
                flush=True,
            )

        rows = [done_map[str(t["task_id"])] for t in tasks if str(t["task_id"]) in done_map]
        m_sum = _summarize_method_rows(rows)
        summary["methods"][method] = m_sum
        print(
            f"  ==> [{benchmark}/{method}] Func={m_sum['func_pass']*100:.2f}% | "
            f"Sec={m_sum['sec_pass']*100:.2f}% | Func&Sec={m_sum['func_sec_pass']*100:.2f}% | "
            f"Reg={m_sum.get('functional_regression_rate', 0.0)*100:.2f}%",
            flush=True,
        )

    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="v9 CleanPatch MI300X-Saturated Evaluation Pipeline")
    ap.add_argument("--model", required=True, help="Local path to frozen HF model")
    ap.add_argument("--model-short", required=True, help="Short identifier (e.g., qwen2.5-coder-7b)")
    ap.add_argument("--out-dir", required=True, help="Output directory under experiments/v9_cleanpatch/runs/<model>")
    ap.add_argument("--reuse-v8-dir", default="", help="Optional read-only v8 runs/<model> dir to reuse 8-cand pools & baselines")
    ap.add_argument("--benchmarks", nargs="+", default=["seccodeplt", "cweval", "baxbench_flask", "humaneval_plus"])
    ap.add_argument("--stage", choices=["full_only", "ablations", "all"], default="full_only")
    ap.add_argument("--methods", nargs="+", default=None, help="Explicit method override")
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--vllm-gpu-util", type=float, default=0.55)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gen-batch-size", type=int, default=128)
    ap.add_argument("--state-batch-size", type=int, default=64)
    ap.add_argument("--task-batch-size", type=int, default=164)
    ap.add_argument("--eval-workers", type=int, default=20)
    ap.add_argument("--no-semgrep", action="store_true")
    ap.add_argument("--recalibrate-tau", action="store_true", help="Fast-recalibrate statement thresholds on cal_val")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_v8_dir = Path(args.reuse_v8_dir) if args.reuse_v8_dir else None

    backend = build_backend(
        args.model,
        backend_mode=args.backend,
        device=args.device,
        dtype=args.dtype,
        gen_batch_size=args.gen_batch_size,
        state_batch_size=args.state_batch_size,
        vllm_gpu_util=args.vllm_gpu_util,
        max_model_len=args.max_model_len,
    )

    try:
        bundle, rq1 = run_stage1_and_rq1(
            backend, out_dir, seed=args.seed, recalibrate_tau=bool(args.recalibrate_tau)
        )
        print(
            f"[RQ1 v9 DONE] {args.model_short} ({backend.engine_name}): "
            f"Orig={rq1['original_auroc_purified']*100:.2f}% | "
            f"Obf={rq1['combined_obf_auroc_purified']*100:.2f}% | "
            f"LocTop2={rq1['statement_localization_top2_hit_rate']*100:.2f}% | "
            f"InDistVal={rq1['cal_val_in_dist_vuln_rate']*100:.1f}% | "
            f"PrimeVul={rq1['primevul_406_auroc_purified']*100:.2f}%",
            flush=True,
        )

        for bench in args.benchmarks:
            if args.methods is not None:
                bench_methods = list(args.methods)
            elif args.stage == "full_only":
                bench_methods = list(V9_FULL_METHODS)
            elif args.stage == "ablations":
                bench_methods = list(V9_HUMANEVAL_ABLATION_METHODS if bench == "humaneval_plus" else V9_ABLATION_METHODS)
            else:
                bench_methods = list(
                    (V9_FULL_METHODS + V9_HUMANEVAL_ABLATION_METHODS)
                    if bench == "humaneval_plus"
                    else (V9_FULL_METHODS + V9_ABLATION_METHODS)
                )

            run_benchmark_suite(
                backend=backend,
                bundle=bundle,
                benchmark=bench,
                methods=bench_methods,
                out_dir=out_dir,
                reuse_v8_dir=reuse_v8_dir,
                seed=args.seed,
                use_semgrep=(not args.no_semgrep),
                max_tasks=args.max_tasks,
                task_batch_size=args.task_batch_size,
                eval_workers=args.eval_workers,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
