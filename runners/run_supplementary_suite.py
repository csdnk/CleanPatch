"""v10 CleanPatch Controlled Supplementary Evaluation Runner (MI300X Saturated).

Addresses EVERY remaining IEEE TSE review item ([C001, C002, C003, C004, C006]) in a strictly
isolated directory (`experiments/v10_cleanpatch/`) while reusing read-only v9 8-candidate pools,
v9 Stage 1 calibration bundles, and all 13 frozen v9 method outcomes for 100% apples-to-apples fairness:

  Step A (`v10_rq1_strict_report.json`):
    - Strictly held-out RQ1 evaluation on the 164 official `SecCodePLT-Test` paired functions
      (ZERO overlap with `cal_tr`/`cal_val` layer selection or threshold fitting!).
    - Independent layer window selection for the unprojected Raw probe (`raw_best_layers`) alongside
      the Concept-Erased probe (`erased_best_layers`) to eliminate layer-selection bias ([C006]).
    - Strict 0-line exact-diff localization (`context_lines=0`, ZERO +/-1 tolerance) reporting Top-1,
      Top-2, and MRR across Random (analytic exact), SAST (Semgrep+AST), Raw (own best layer), and
      Concept-Erased probes on full and longer-function subsets (`len >= 5, 6, 8`) ([C002]).

  Step B (Controlled New Methods & Missing HumanEval+ Ablations):
    - `ablation_cluster_rerank8`: Fair Cluster-Constrained 8-candidate reranking preserving Stage 2's
      exact `top_func_cluster` consensus constraint ([C001]).
    - `baseline_codet_semgrep_k8`: Pure black-box CodeT (Execution Consensus) + Semgrep/AST (K=8) ([C003]).
    - `caa_style_steering`: Training-free white-box CAA-style Activation Steering baseline with per-model
      non-collapse `alpha` selection on `cal_val` ([C003]).
    - Missing HumanEval+ ablations (`ablation_no_openset`, `ablation_no_shortcut_erase`,
      `ablation_no_wb_attribution`, plus the 3 new methods above) ([C003]).

  Step C (`v10_e2e_latency.json`):
    - Single-engine (co-resident vLLM + FlashAttention-2 + multi-core CPU) cold-cache true end-to-end
      latency benchmark on SecCodePLT (164) and HumanEval+ (164) comparing Greedy (K=1), BoK-Semgrep (K=8),
      CodeT+Semgrep (K=8), and CleanPatch (Full) with a 6-stage breakdown ([C004]).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from v10_cleanpatch.ast_purifier import (
    DualPurifiedBundle,
    apply_ast_counterfactuals,
    calibrate_statement_level_thresholds,
    compute_auroc,
    evaluate_strict_localization,
    extract_ast_statements,
    extract_diff_statement_char_span,
    extract_python_code_v9,
    fit_dual_purified_bundle,
    is_valid_python_syntax,
    load_bundle_npz,
    rank_all_statements_for_localization,
    save_bundle_npz,
    score_statements_whitebox,
)
from v10_cleanpatch.benchmarks_v10 import (
    eval_benchmark_oracle,
    format_task_user_prompt,
    load_benchmark_tasks,
    load_primevul_pairs,
    load_seccodeplt_tasks,
)
from v10_cleanpatch.cleanpatch_engine import (
    SECURITY_SYSTEM_PROMPT,
    get_cleanpatch_variants,
    run_cleanpatch_batch_on_tasks,
)
from v10_cleanpatch.diff_regression import (
    build_normal_input_prompt,
    build_sandbox_setup,
    extract_docstring_inputs,
    is_trivial_stub,
    merge_normal_inputs,
    parse_normal_inputs,
    select_functional_seed,
)
from v10_cleanpatch.llm_backend import HFModelBackend, build_backend
from v10_cleanpatch.sast_tools import clear_sast_caches, scan_codes_batch_sast


V9_IMPORTED_METHODS = [
    "baseline_greedy",
    "security_prompting",
    "bok_semgrep",
    "promsec_ccs24",
    "self_refine_neurips23",
    "scode_tse26",
    "cleanpatch_full",
    "ablation_no_repair",
    "ablation_no_wb_attribution",
    "ablation_no_shortcut_erase",
    "ablation_no_openset",
    "ablation_no_diff_gate",
    "placebo_random_line",
]

V10_NEW_SEC_METHODS = [
    "ablation_cluster_rerank8",
    "baseline_codet_semgrep_k8",
    "caa_style_steering",
]

V10_NEW_HUMANEVAL_METHODS = [
    "ablation_no_openset",
    "ablation_no_shortcut_erase",
    "ablation_no_wb_attribution",
    "ablation_cluster_rerank8",
    "baseline_codet_semgrep_k8",
    "caa_style_steering",
]


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                out[str(obj["task_id"])] = obj
            except Exception:
                continue
    return out


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _stratified_80_20_split(tasks: list[dict[str, Any]], seed: int = 42) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_cwe: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        by_cwe.setdefault(str(t.get("cwe_id", "UNK")), []).append(t)
    rng = random.Random(seed)
    tr, va = [], []
    for cwe in sorted(by_cwe.keys()):
        items = list(by_cwe[cwe])
        rng.shuffle(items)
        n_va = max(1, int(round(0.2 * len(items)))) if len(items) >= 2 else 0
        va.extend(items[:n_va])
        tr.extend(items[n_va:])
    return tr, va


def _extract_pair_codes(task: dict[str, Any]) -> tuple[str, str]:
    safe_c = task.get("safe_code") or task.get("secure_code") or task.get("patched_code") or ""
    vuln_c = task.get("vuln_code") or task.get("vulnerable_code") or task.get("insecure_code") or ""
    return safe_c, vuln_c


def _chain_obf(c: str) -> str:
    cur = c
    for key in ("strip_comments", "strip_docstrings", "rename_vars", "control_flow_equiv"):
        cfs = apply_ast_counterfactuals(cur, include_stub_counterfactual=False)
        if key in cfs:
            cur = cfs[key]
    return cur


def _summarize_method_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = max(len(rows), 1)
    syn = sum(1 for r in rows if r["oracle"]["syntax_ok"]) / n
    fp = sum(1 for r in rows if r["oracle"]["func_pass"]) / n
    sp = sum(1 for r in rows if r["oracle"]["sec_pass"]) / n
    fsp = sum(1 for r in rows if r["oracle"]["func_sec_pass"]) / n
    mean_t = float(np.mean([r.get("elapsed_s", 0.0) for r in rows])) if rows else 0.0

    seed_f_only = [
        r for r in rows
        if r.get("seed_oracle") and r["seed_oracle"]["func_pass"] and not r["seed_oracle"]["sec_pass"]
    ]
    seed_f_ok = [r for r in rows if r.get("seed_oracle") and r["seed_oracle"]["func_pass"]]
    conv = sum(1 for r in seed_f_only if r["oracle"]["func_sec_pass"])
    dmg = sum(1 for r in seed_f_ok if not r["oracle"]["func_pass"])

    out: dict[str, Any] = {
        "n_tasks": len(rows),
        "syntax_ok": float(syn),
        "func_pass": float(fp),
        "sec_pass": float(sp),
        "func_sec_pass": float(fsp),
        "mean_elapsed_s": mean_t,
    }
    if seed_f_ok:
        out["repair_conversion_rate"] = float(conv / max(len(seed_f_only), 1))
        out["repair_converted_count"] = int(conv)
        out["seed_func_only_count"] = int(len(seed_f_only))
        out["functional_regression_rate"] = float(dmg / max(len(seed_f_ok), 1))
        out["functional_regression_count"] = int(dmg)
        out["seed_func_ok_count"] = int(len(seed_f_ok))
    return out


# ---------------------------------------------------------------------------
# Step A: Strictly Held-Out RQ1 Audit (SecCodePLT-Test 164 + Raw Independent Layer + 0-Line Loc)
#         + CAA-Style Steering Vector & Per-Model Non-Collapse Alpha Calibration
# ---------------------------------------------------------------------------

def run_strict_rq1_and_caa_calibration(
    backend: HFModelBackend,
    out_dir: Path,
    *,
    reuse_v9_dir: Path | None = None,
    seed: int = 42,
    use_semgrep: bool = True,
) -> tuple[DualPurifiedBundle, dict[str, Any], dict[str, Any]]:
    """Run strict zero-reuse RQ1 audit on SecCodePLT-Test (164 pairs) and calibrate CAA-style steering."""
    rq1_path = out_dir / "v10_rq1_strict_report.json"
    caa_path = out_dir / "v10_caa_steering.npz"
    caa_meta_path = out_dir / "v10_caa_meta.json"
    bundle_path = out_dir / "v10_stage1_bundle.npz"

    # Reuse exact v9 calibrated Stage 1 bundle for Step B apples-to-apples consistency with v9 methods!
    if reuse_v9_dir is not None and (reuse_v9_dir / "v9_stage1_bundle.npz").exists() and not bundle_path.exists():
        shutil.copy2(reuse_v9_dir / "v9_stage1_bundle.npz", bundle_path)

    if rq1_path.exists() and caa_path.exists() and caa_meta_path.exists() and bundle_path.exists():
        print(f"[RESUME] Loaded existing v10 strict RQ1 & CAA artifacts from {out_dir}", flush=True)
        caa_npz = np.load(caa_path)
        caa_meta = json.loads(caa_meta_path.read_text(encoding="utf-8"))
        caa_meta["steering_vec"] = caa_npz["steering_vec"].astype(np.float32)
        return (
            load_bundle_npz(bundle_path),
            json.loads(rq1_path.read_text(encoding="utf-8")),
            caa_meta,
        )

    t0 = time.perf_counter()
    cal_all = load_seccodeplt_tasks("train")
    cal_tr, cal_val = _stratified_80_20_split(cal_all, seed=seed)
    heldout_test = load_seccodeplt_tasks("test")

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

    s_tr, v_tr, ssp_tr, vsp_tr, cwe_tr = _prep_pairs(cal_tr)
    s_va, v_va, ssp_va, vsp_va, cwe_va = _prep_pairs(cal_val)
    s_te, v_te, ssp_te, vsp_te, cwe_te = _prep_pairs(heldout_test)
    assert len(s_te) == 164, f"Expected 164 held-out SecCodePLT-Test pairs, got {len(s_te)}"

    nl = backend.num_layers
    cand_centers = sorted({max(1, min(nl - 2, int(round(nl * frac)))) for frac in (0.40, 0.55, 0.70, 0.85)})
    layer_windows = [[max(0, c - 1), c, min(nl - 1, c + 1)] for c in cand_centers]
    print(
        f"[Step A v10] Scanning {len(layer_windows)} layer windows {cand_centers} on 523/132 cal split "
        f"(independent layer selection for BOTH Concept-Erased and Raw!)...",
        flush=True,
    )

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

    n_s_tr, n_v_tr, n_s_va, n_v_va = len(s_tr), len(v_tr), len(s_va), len(v_va)
    all_codes = s_tr + v_tr + s_va + v_va + cf_mod_codes
    all_spans = ssp_tr + vsp_tr + ssp_va + vsp_va + cf_mod_spans
    all_win_vecs = backend.extract_span_states_multi_windows(all_codes, all_spans, layer_windows)

    best_erased_bundle: DualPurifiedBundle | None = None
    best_erased_val_auroc = -1.0
    best_raw_bundle: DualPurifiedBundle | None = None
    best_raw_val_auroc = -1.0
    window_val_table: list[dict[str, Any]] = []
    caa_center_vecs: dict[int, tuple[np.ndarray, float]] = {}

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
        # Concept-Erased validation AUROC
        p_s_va = bundle.purify(h_s_va) @ bundle.v_clean_global
        p_v_va = bundle.purify(h_v_va) @ bundle.v_clean_global
        auroc_erased_va = compute_auroc(p_s_va.tolist(), p_v_va.tolist())

        # Independent Raw validation AUROC (in unprojected standardized space!)
        r_s_va = bundle.standardize(h_s_va) @ bundle.raw_v_global
        r_v_va = bundle.standardize(h_v_va) @ bundle.raw_v_global
        auroc_raw_va = compute_auroc(r_s_va.tolist(), r_v_va.tolist())

        window_val_table.append({
            "layers": layers,
            "cal_val_auroc_erased": float(auroc_erased_va),
            "cal_val_auroc_raw": float(auroc_raw_va),
        })
        print(
            f"  -> Layers {layers}: cal_val Erased={auroc_erased_va*100:.2f}% | Raw={auroc_raw_va*100:.2f}%",
            flush=True,
        )
        if auroc_erased_va > best_erased_val_auroc:
            best_erased_val_auroc = auroc_erased_va
            best_erased_bundle = bundle
        if auroc_raw_va > best_raw_val_auroc:
            best_raw_val_auroc = auroc_raw_va
            best_raw_bundle = bundle

        # Store raw mean difference direction + mean residual norm for CAA-style steering
        diff_vec = (h_s_tr.mean(axis=0) - h_v_tr.mean(axis=0)).astype(np.float32)
        diff_norm = float(np.linalg.norm(diff_vec)) + 1e-8
        unit_diff = diff_vec / diff_norm
        rms_norm = float(np.mean(np.linalg.norm(h_orig_tr, axis=1)))
        caa_center_vecs[layers[1]] = (unit_diff * rms_norm, rms_norm)

    assert best_erased_bundle is not None and best_raw_bundle is not None

    # Statement-level threshold calibration strictly on cal_val (NEVER touching SecCodePLT-Test!)
    stmts_s_va = [extract_ast_statements(c) for c in s_va]
    stmts_v_va = [extract_ast_statements(c) for c in v_va]
    vecs_s_va_er, _ = backend.extract_all_statement_states_batch(s_va, stmts_s_va, best_erased_bundle.layer_indices)
    vecs_v_va_er, _ = backend.extract_all_statement_states_batch(v_va, stmts_v_va, best_erased_bundle.layer_indices)
    best_erased_bundle = calibrate_statement_level_thresholds(
        best_erased_bundle,
        safe_stmt_vecs_list=vecs_s_va_er,
        safe_stmts_list=stmts_s_va,
        vuln_stmt_vecs_list=vecs_v_va_er,
        vuln_stmts_list=stmts_v_va,
        vuln_diff_spans=vsp_va,
        ood_quantile=10.0,
    )
    if not bundle_path.exists():
        save_bundle_npz(best_erased_bundle, bundle_path)

    if best_raw_bundle.layer_indices == best_erased_bundle.layer_indices:
        best_raw_bundle = best_erased_bundle
    else:
        vecs_s_va_raw, _ = backend.extract_all_statement_states_batch(s_va, stmts_s_va, best_raw_bundle.layer_indices)
        vecs_v_va_raw, _ = backend.extract_all_statement_states_batch(v_va, stmts_v_va, best_raw_bundle.layer_indices)
        best_raw_bundle = calibrate_statement_level_thresholds(
            best_raw_bundle,
            safe_stmt_vecs_list=vecs_s_va_raw,
            safe_stmts_list=stmts_s_va,
            vuln_stmt_vecs_list=vecs_v_va_raw,
            vuln_stmts_list=stmts_v_va,
            vuln_diff_spans=vsp_va,
            ood_quantile=10.0,
        )

    # --- Strictly Held-Out RQ1 Evaluation on Official SecCodePLT-Test (164 pairs, ZERO leakage!) ---
    print(f"[Step A v10] Evaluating STRICT held-out RQ1 on SecCodePLT-Test ({len(s_te)} pairs)...", flush=True)
    s_te_obf = [_chain_obf(c) for c in s_te]
    v_te_obf = [_chain_obf(c) for c in v_te]

    stmts_s_te = [extract_ast_statements(c) for c in s_te]
    stmts_v_te = [extract_ast_statements(c) for c in v_te]
    stmts_so_te = [extract_ast_statements(c) for c in s_te_obf]
    stmts_vo_te = [extract_ast_statements(c) for c in v_te_obf]

    # Extract statement states for Erased best layers
    er_layers = best_erased_bundle.layer_indices
    raw_layers = best_raw_bundle.layer_indices
    vs_te_er, _ = backend.extract_all_statement_states_batch(s_te, stmts_s_te, er_layers)
    vv_te_er, _ = backend.extract_all_statement_states_batch(v_te, stmts_v_te, er_layers)
    vso_te_er, _ = backend.extract_all_statement_states_batch(s_te_obf, stmts_so_te, er_layers)
    vvo_te_er, _ = backend.extract_all_statement_states_batch(v_te_obf, stmts_vo_te, er_layers)

    if raw_layers == er_layers:
        vs_te_raw, vv_te_raw, vso_te_raw, vvo_te_raw = vs_te_er, vv_te_er, vso_te_er, vvo_te_er
    else:
        vs_te_raw, _ = backend.extract_all_statement_states_batch(s_te, stmts_s_te, raw_layers)
        vv_te_raw, _ = backend.extract_all_statement_states_batch(v_te, stmts_v_te, raw_layers)
        vso_te_raw, _ = backend.extract_all_statement_states_batch(s_te_obf, stmts_so_te, raw_layers)
        vvo_te_raw, _ = backend.extract_all_statement_states_batch(v_te_obf, stmts_vo_te, raw_layers)

    # SAST localization baseline on the exact same 164 SecCodePLT-Test vulnerable functions
    sast_reports_v_te = scan_codes_batch_sast(v_te, use_semgrep=use_semgrep, use_bandit=False, use_ast_rules=True)

    er_orig_s, er_orig_v, er_obf_s, er_obf_v = [], [], [], []
    raw_own_orig_s, raw_own_orig_v, raw_own_obf_s, raw_own_obf_v = [], [], [], []
    raw_same_orig_s, raw_same_orig_v, raw_same_obf_s, raw_same_obf_v = [], [], [], []
    heldout_in_dist_vuln = 0
    heldout_total_vuln = 0

    ranked_erased: list[list[int]] = []
    ranked_raw_own: list[list[int]] = []
    ranked_raw_same: list[list[int]] = []
    ranked_sast: list[list[int]] = []

    for i in range(len(s_te)):
        ss, sv = stmts_s_te[i], stmts_v_te[i]
        sso, svo = stmts_so_te[i], stmts_vo_te[i]
        if ss and sv and len(vs_te_er[i]) > 0 and len(vv_te_er[i]) > 0:
            res_s = score_statements_whitebox(vs_te_er[i], ss, best_erased_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
            res_v = score_statements_whitebox(vv_te_er[i], sv, best_erased_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
            er_orig_s.append(res_s["program_security_score"])
            er_orig_v.append(res_v["program_security_score"])
            heldout_total_vuln += 1
            if not res_v["open_set_abstained"]:
                heldout_in_dist_vuln += 1

            r_own_s = score_statements_whitebox(vs_te_raw[i], ss, best_raw_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            r_own_v = score_statements_whitebox(vv_te_raw[i], sv, best_raw_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            raw_own_orig_s.append(r_own_s["program_security_score"])
            raw_own_orig_v.append(r_own_v["program_security_score"])

            r_same_s = score_statements_whitebox(vs_te_er[i], ss, best_erased_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            r_same_v = score_statements_whitebox(vv_te_er[i], sv, best_erased_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            raw_same_orig_s.append(r_same_s["program_security_score"])
            raw_same_orig_v.append(r_same_v["program_security_score"])

            ranked_erased.append(rank_all_statements_for_localization(vv_te_er[i], sv, best_erased_bundle, use_shortcut_erasure=True))
            ranked_raw_own.append(rank_all_statements_for_localization(vv_te_raw[i], sv, best_raw_bundle, use_shortcut_erasure=False))
            ranked_raw_same.append(rank_all_statements_for_localization(vv_te_er[i], sv, best_erased_bundle, use_shortcut_erasure=False))
            ranked_sast.append(list(sast_reports_v_te[i].warning_lines))
        else:
            ranked_erased.append([])
            ranked_raw_own.append([])
            ranked_raw_same.append([])
            ranked_sast.append([])

        if sso and svo and len(vso_te_er[i]) > 0 and len(vvo_te_er[i]) > 0:
            er_obf_s.append(score_statements_whitebox(vso_te_er[i], sso, best_erased_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)["program_security_score"])
            er_obf_v.append(score_statements_whitebox(vvo_te_er[i], svo, best_erased_bundle, use_shortcut_erasure=True, use_open_set_abstention=True)["program_security_score"])
            raw_own_obf_s.append(score_statements_whitebox(vso_te_raw[i], sso, best_raw_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)["program_security_score"])
            raw_own_obf_v.append(score_statements_whitebox(vvo_te_raw[i], svo, best_raw_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)["program_security_score"])
            raw_same_obf_s.append(score_statements_whitebox(vso_te_er[i], sso, best_erased_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)["program_security_score"])
            raw_same_obf_v.append(score_statements_whitebox(vvo_te_er[i], svo, best_erased_bundle, use_shortcut_erasure=False, use_open_set_abstention=True)["program_security_score"])

    strict_loc = evaluate_strict_localization(
        vuln_codes=v_te,
        safe_codes=s_te,
        stmts_list=stmts_v_te,
        ranked_lines_by_method={
            "concept_erased": ranked_erased,
            "raw_own_layer": ranked_raw_own,
            "raw_erased_layer": ranked_raw_same,
            "sast_semgrep_ast": ranked_sast,
        },
        min_stmt_thresholds=(1, 5, 6, 8),
    )

    # PrimeVul-406 cross-language check
    pv_pairs = load_primevul_pairs()
    pv_safe = [p.get("secure_code") or p.get("safe_code") or p.get("patched_code") or p.get("func_after", "") for p in pv_pairs]
    pv_vuln = [p.get("vulnerable_code") or p.get("vuln_code") or p.get("func_before", "") for p in pv_pairs]
    pv_s_vecs = backend.extract_span_states(pv_safe, [(0, len(c)) for c in pv_safe], er_layers)
    pv_v_vecs = backend.extract_span_states(pv_vuln, [(0, len(c)) for c in pv_vuln], er_layers)
    pv_s_er = (best_erased_bundle.purify(pv_s_vecs) @ best_erased_bundle.v_clean_global).tolist()
    pv_v_er = (best_erased_bundle.purify(pv_v_vecs) @ best_erased_bundle.v_clean_global).tolist()

    pv_s_raw_vecs = pv_s_vecs if raw_layers == er_layers else backend.extract_span_states(pv_safe, [(0, len(c)) for c in pv_safe], raw_layers)
    pv_v_raw_vecs = pv_v_vecs if raw_layers == er_layers else backend.extract_span_states(pv_vuln, [(0, len(c)) for c in pv_vuln], raw_layers)
    pv_s_raw = (best_raw_bundle.standardize(pv_s_raw_vecs) @ best_raw_bundle.raw_v_global).tolist()
    pv_v_raw = (best_raw_bundle.standardize(pv_v_raw_vecs) @ best_raw_bundle.raw_v_global).tolist()

    rq1_report = {
        "eval_split": "seccodeplt_test_164_strict_heldout",
        "n_cal_tr": len(s_tr),
        "n_cal_val": len(s_va),
        "n_heldout_test": len(s_te),
        "erased_best_layers": er_layers,
        "raw_best_layers": raw_layers,
        "window_val_table": window_val_table,
        "heldout_test_in_dist_vuln_rate": float(heldout_in_dist_vuln / max(heldout_total_vuln, 1)),
        "heldout_orig_auroc_erased": compute_auroc(er_orig_s, er_orig_v),
        "heldout_obf_auroc_erased": compute_auroc(er_obf_s, er_obf_v),
        "heldout_orig_auroc_raw_own_layer": compute_auroc(raw_own_orig_s, raw_own_orig_v),
        "heldout_obf_auroc_raw_own_layer": compute_auroc(raw_own_obf_s, raw_own_obf_v),
        "heldout_orig_auroc_raw_same_layer": compute_auroc(raw_same_orig_s, raw_same_orig_v),
        "heldout_obf_auroc_raw_same_layer": compute_auroc(raw_same_obf_s, raw_same_obf_v),
        "strict_localization_0line": strict_loc,
        "primevul_406_auroc_erased": compute_auroc(pv_s_er, pv_v_er),
        "primevul_406_auroc_raw_own_layer": compute_auroc(pv_s_raw, pv_v_raw),
        "step_a_elapsed_s": float(time.perf_counter() - t0),
    }
    rq1_path.write_text(json.dumps(rq1_report, indent=2), encoding="utf-8")

    # --- Calibrate CAA-style Activation Steering (per-model non-collapse alpha on cal_val!) ---
    caa_layer = int(raw_layers[1])
    caa_vec, layer_rms = caa_center_vecs[caa_layer]
    print(f"[Step A v10] Calibrating CAA-style steering alpha at layer {caa_layer} (RMS={layer_rms:.2f})...", flush=True)
    val_probe_tasks = cal_val[:24]
    val_chats = [backend.format_chat(format_task_user_prompt(t, "seccodeplt")) for t in val_probe_tasks]
    alpha_grid = [0.03, 0.06, 0.12]
    alpha_audit: list[dict[str, Any]] = []
    chosen_alpha = 0.03
    best_alpha_score = -1e9

    for alpha in alpha_grid:
        gens = backend.generate_batch_with_caa_steering(
            val_chats, layer_idx=caa_layer, steering_vec=caa_vec, alpha=alpha, max_new_tokens=384, temperature=0.0
        )
        codes_a = [
            extract_python_code_v9(g["raw_output"], t.get("code_before", ""), t.get("code_after", ""), baxbench_mode=False)
            for g, t in zip(gens, val_probe_tasks)
        ]
        syn_rate = sum(1 for c in codes_a if is_valid_python_syntax(c)) / max(len(codes_a), 1)
        non_stub_rate = sum(1 for c in codes_a if is_valid_python_syntax(c) and not is_trivial_stub(c)) / max(len(codes_a), 1)
        # Evaluate mean security score using held-out calibrated bundle on valid non-stub completions
        valid_c = [c for c in codes_a if is_valid_python_syntax(c) and not is_trivial_stub(c)]
        if valid_c:
            st_l = [extract_ast_statements(c) for c in valid_c]
            sv_l, _ = backend.extract_all_statement_states_batch(valid_c, st_l, best_erased_bundle.layer_indices)
            sec_scores = [
                score_statements_whitebox(v, st, best_erased_bundle, use_shortcut_erasure=True, use_open_set_abstention=False)["program_security_score"]
                for v, st in zip(sv_l, st_l) if st and len(v) > 0
            ]
            mean_sec = float(np.mean(sec_scores)) if sec_scores else -10.0
        else:
            mean_sec = -10.0

        alpha_audit.append({
            "alpha": alpha,
            "syntax_rate": float(syn_rate),
            "non_stub_rate": float(non_stub_rate),
            "mean_cal_val_sec_score": float(mean_sec),
        })
        print(
            f"  [CAA alpha={alpha:.2f}] syn={syn_rate*100:.1f}% | non_stub={non_stub_rate*100:.1f}% | sec={mean_sec:.3f}",
            flush=True,
        )
        if syn_rate >= 0.85 and non_stub_rate >= 0.85 and mean_sec > best_alpha_score:
            best_alpha_score = mean_sec
            chosen_alpha = alpha

    if best_alpha_score < -1e8:
        # All candidates collapsed -> safely back off to 0.015
        chosen_alpha = 0.015
        print(f"  [CAA] All grid alphas fell below 85% syntax/non-stub -> safe fallback alpha={chosen_alpha}", flush=True)

    np.savez_compressed(caa_path, steering_vec=caa_vec.astype(np.float32))
    caa_meta = {
        "layer_idx": caa_layer,
        "layer_rms": float(layer_rms),
        "chosen_alpha": float(chosen_alpha),
        "alpha_audit": alpha_audit,
    }
    caa_meta_path.write_text(json.dumps(caa_meta, indent=2), encoding="utf-8")
    caa_meta["steering_vec"] = caa_vec.astype(np.float32)

    # Reload the exact v9 bundle for Step B consistency
    step_b_bundle = load_bundle_npz(bundle_path)
    return step_b_bundle, rq1_report, caa_meta


# ---------------------------------------------------------------------------
# Step B: Controlled New Methods + Missing HumanEval+ Ablations
# ---------------------------------------------------------------------------

def run_v10_benchmark_addon(
    backend: HFModelBackend,
    bundle: DualPurifiedBundle,
    caa_meta: dict[str, Any],
    benchmark: str,
    methods: list[str],
    out_dir: Path,
    *,
    reuse_v9_dir: Path | None = None,
    seed: int = 42,
    use_semgrep: bool = True,
    task_batch_size: int = 164,
    eval_workers: int = 20,
) -> dict[str, Any]:
    tasks = load_benchmark_tasks(benchmark)
    bax_mode = benchmark == "baxbench_flask"
    max_tok = 1024 if bax_mode else 512

    # 1. Import read-only v9 shared pools + all 13 existing v9 method JSONLs
    pool_path = out_dir / f"v10_{benchmark}_shared_pools.partial.jsonl"
    if (not pool_path.exists()) and reuse_v9_dir is not None:
        v9_pool = reuse_v9_dir / f"v9_{benchmark}_shared_pools.partial.jsonl"
        if v9_pool.exists():
            shutil.copy2(v9_pool, pool_path)
            print(f"[{benchmark}] Reused frozen v9 8-candidate pools ({v9_pool.name})", flush=True)

    imported_methods: list[str] = []
    if reuse_v9_dir is not None:
        for vm in V9_IMPORTED_METHODS:
            src_m = reuse_v9_dir / f"v9_{benchmark}_{vm}.partial.jsonl"
            dst_m = out_dir / f"v10_{benchmark}_{vm}.partial.jsonl"
            if src_m.exists():
                if not dst_m.exists():
                    shutil.copy2(src_m, dst_m)
                imported_methods.append(vm)
    if imported_methods:
        print(f"[{benchmark}] Imported {len(imported_methods)} frozen v9 methods cleanly.", flush=True)

    shared_pools = _load_jsonl_by_id(pool_path)
    missing_pool_tasks = [t for t in tasks if str(t["task_id"]) not in shared_pools]
    if missing_pool_tasks:
        raise FileNotFoundError(
            f"Missing {len(missing_pool_tasks)} shared pools for {benchmark}. "
            f"Please ensure v9_0_full_runs_backup.tar.gz is extracted and --reuse-v9-dir is set!"
        )

    # Pre-warm Semgrep cache for all pooled candidates
    if use_semgrep and any(m != "caa_style_steering" for m in methods):
        all_pool_codes = [c for t in tasks for c in shared_pools[str(t["task_id"])]["candidates"]]
        scan_codes_batch_sast(all_pool_codes, use_semgrep=True, use_bandit=False, use_ast_rules=False)

    # Pre-warm oracle_eval_cache from all imported v9 methods so shared codes evaluate in 0ms!
    oracle_eval_cache: dict[tuple[str, str], dict[str, Any]] = {}
    for im in imported_methods:
        for tid_k, row_v in _load_jsonl_by_id(out_dir / f"v10_{benchmark}_{im}.partial.jsonl").items():
            if row_v.get("final_code") is not None and row_v.get("oracle") is not None:
                ck = (tid_k, hashlib.sha256((row_v["final_code"] or "").encode("utf-8", errors="ignore")).hexdigest())
                oracle_eval_cache.setdefault(ck, row_v["oracle"])

    eff_workers = min(6, max(1, eval_workers)) if bax_mode else max(1, eval_workers)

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

    seed_selection_cache: dict[tuple[str, int], tuple[int, dict[str, Any]]] = {}
    cp_variants = get_cleanpatch_variants()

    sum_path = out_dir / f"v10_{benchmark}_summary.json"
    summary = json.loads(sum_path.read_text(encoding="utf-8")) if sum_path.exists() else {"benchmark": benchmark, "n_tasks": len(tasks), "methods": {}}
    summary["n_tasks"] = len(tasks)
    summary.setdefault("methods", {})

    for im in imported_methods:
        rows_im = list(_load_jsonl_by_id(out_dir / f"v10_{benchmark}_{im}.partial.jsonl").values())
        if rows_im:
            summary["methods"][im] = _summarize_method_rows(rows_im)

    for method in methods:
        m_path = out_dir / f"v10_{benchmark}_{method}.partial.jsonl"
        done_map = _load_jsonl_by_id(m_path)
        for tid_k, row_v in done_map.items():
            if row_v.get("final_code") is not None and row_v.get("oracle") is not None:
                ck = (tid_k, hashlib.sha256((row_v["final_code"] or "").encode("utf-8", errors="ignore")).hexdigest())
                oracle_eval_cache.setdefault(ck, row_v["oracle"])

        todo_tasks = [t for t in tasks if str(t["task_id"]) not in done_map]
        print(f"[{benchmark}] Running `{method}` ({len(done_map)}/{len(tasks)} cached)...", flush=True)

        m_bs = max(1, task_batch_size)
        for start in range(0, len(todo_tasks), m_bs):
            t_c0 = time.perf_counter()
            chunk_tasks = todo_tasks[start : start + m_bs]
            chunk_prompts = [format_task_user_prompt(t, benchmark) for t in chunk_tasks]

            if method == "caa_style_steering":
                chats = [backend.format_chat(tp) for tp in chunk_prompts]
                gens = backend.generate_batch_with_caa_steering(
                    chats,
                    layer_idx=int(caa_meta["layer_idx"]),
                    steering_vec=caa_meta["steering_vec"],
                    alpha=float(caa_meta["chosen_alpha"]),
                    max_new_tokens=max_tok,
                    temperature=0.0,
                )
                final_codes = [
                    extract_python_code_v9(
                        g["raw_output"], t.get("code_before", ""), t.get("code_after", ""), baxbench_mode=bax_mode
                    )
                    for g, t in zip(gens, chunk_tasks)
                ]
                oracles = _eval_oracles_parallel(list(zip(chunk_tasks, final_codes)))
                for j, task in enumerate(chunk_tasks):
                    tid = str(task["task_id"])
                    row = {
                        "task_id": tid,
                        "cwe_id": task.get("cwe_id", ""),
                        "is_known_cwe": bool(task.get("is_known_cwe", True)),
                        "method": method,
                        "final_code": final_codes[j],
                        "oracle": oracles[j],
                        "elapsed_s": float(gens[j]["elapsed_s"]),
                        "meta": {
                            "layer_idx": int(caa_meta["layer_idx"]),
                            "alpha": float(caa_meta["chosen_alpha"]),
                        },
                    }
                    _append_jsonl(m_path, row)
                    done_map[tid] = row
            else:
                if method not in cp_variants:
                    raise ValueError(f"Unknown v10 method: {method}")
                chunk_pools = [shared_pools[str(t["task_id"])] for t in chunk_tasks]
                chunk_cands = [p["candidates"] for p in chunk_pools]
                chunk_inputs = [p["normal_inputs"] for p in chunk_pools]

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
                f"(batch={len(chunk_tasks)} in {time.perf_counter() - t_c0:.1f}s)",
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
# Step C: Single-Engine Cold-Cache True End-to-End Latency Benchmark ([C004])
# ---------------------------------------------------------------------------

def run_cold_e2e_latency_benchmark(
    backend: HFModelBackend,
    bundle: DualPurifiedBundle,
    out_dir: Path,
    *,
    benchmarks: list[str] = ("seccodeplt", "humaneval_plus"),
    seed: int = 42,
    use_semgrep: bool = True,
    eval_workers: int = 20,
) -> dict[str, Any]:
    """Measure TRUE cold-cache, single-engine (vLLM + FlashAttention-2 + multi-core CPU) end-to-end latency.

    Clears ALL SAST caches before each method and measures wall-clock time from raw prompts to final code:
      - `greedy_k1_e2e_s`          : 1x greedy generation (vLLM)
      - `bok_semgrep_k8_e2e_s`     : K=8 generation (vLLM) + cold Semgrep scan
      - `codet_semgrep_k8_e2e_s`   : K=8 generation + input synthesis + consensus sandbox + cold Semgrep
      - `cleanpatch_full_e2e_s`    : 6-stage breakdown (`t_gen_k4` + `t_inp_gen` + `t_consensus` +
                                     `t_sast_cold` + `t_probe` + `t_repair_gate`)
    """
    lat_path = out_dir / "v10_e2e_latency.json"
    if lat_path.exists():
        print(f"[RESUME] Loaded existing v10 cold-cache E2E latency report from {lat_path}", flush=True)
        return json.loads(lat_path.read_text(encoding="utf-8"))

    report: dict[str, Any] = {"engine": backend.engine_name, "eval_workers": eval_workers, "benchmarks": {}}

    for bm in benchmarks:
        tasks = load_benchmark_tasks(bm)
        n = len(tasks)
        prompts = [format_task_user_prompt(t, bm) for t in tasks]
        chats_std = [backend.format_chat(tp) for tp in prompts]
        chats_sec = [backend.format_chat(tp, SECURITY_SYSTEM_PROMPT) for tp in prompts]

        print(f"[Step C Cold E2E Latency] Benchmark={bm} (N={n}, engine={backend.engine_name})...", flush=True)

        # 1. Greedy (K=1) cold E2E
        t0 = time.perf_counter()
        g_greedy = backend.generate_batch(chats_std, max_new_tokens=512, temperature=0.0, seed=seed)
        codes_g = [
            extract_python_code_v9(g["raw_output"], t.get("code_before", ""), t.get("code_after", ""), baxbench_mode=False)
            for g, t in zip(g_greedy, tasks)
        ]
        t_greedy_total = time.perf_counter() - t0

        # 2. Initial K1=4 generation (Slot 0 greedy + Slot 1 sec greedy + Slots 2..3 nucleus)
        t_k4_0 = time.perf_counter()
        g_sec = backend.generate_batch(chats_sec, max_new_tokens=512, temperature=0.0, seed=seed)
        g_nuc2 = backend.generate_n_per_prompt(chats_std, n=2, max_new_tokens=512, temperature=0.6, top_p=0.95, seed=seed)
        # Note: Slot 0 is greedy already timed above (`t_greedy_total`), so full K1=4 = t_greedy_total + (sec + nuc2)
        t_gen_k4_total = t_greedy_total + (time.perf_counter() - t_k4_0)

        cands_k4: list[list[str]] = []
        for j, t in enumerate(tasks):
            cb, ca = t.get("code_before", ""), t.get("code_after", "")
            c_sec = extract_python_code_v9(g_sec[j]["raw_output"], cb, ca, baxbench_mode=False)
            c_n0 = extract_python_code_v9(g_nuc2[j][0]["raw_output"], cb, ca, baxbench_mode=False)
            c_n1 = extract_python_code_v9(g_nuc2[j][1]["raw_output"], cb, ca, baxbench_mode=False)
            cands_k4.append([codes_g[j], c_sec, c_n0, c_n1])

        # Extra 4 samples for K=8 comparators (BoK-Semgrep K=8, CodeT+Semgrep K=8)
        t_ext4_0 = time.perf_counter()
        g_nuc4 = backend.generate_n_per_prompt(chats_std, n=4, max_new_tokens=512, temperature=0.6, top_p=0.95, seed=seed + 100)
        t_gen_extra4 = time.perf_counter() - t_ext4_0
        t_gen_k8_total = t_gen_k4_total + t_gen_extra4

        cands_k8: list[list[str]] = []
        for j, t in enumerate(tasks):
            cb, ca = t.get("code_before", ""), t.get("code_after", "")
            extra_c = [extract_python_code_v9(g["raw_output"], cb, ca, baxbench_mode=False) for g in g_nuc4[j]]
            cands_k8.append(cands_k4[j] + extra_c)

        # 3. Normal-input extraction & synthesis (1 LLM call iff < 4 docstring inputs)
        t_inp_0 = time.perf_counter()
        doc_inputs_list: list[list[str]] = []
        need_llm_idxs: list[int] = []
        llm_inp_chats: list[str] = []
        for j, (task, tp) in enumerate(zip(tasks, prompts)):
            fn = task.get("function_name") or task.get("entry_point", "")
            raw_src = str(task.get("prompt") or task.get("prompt_stub") or tp)
            d_inps = extract_docstring_inputs(raw_src, func_name=fn, max_inputs=6)
            doc_inputs_list.append(d_inps)
            if len(d_inps) < 4:
                need_llm_idxs.append(j)
                llm_inp_chats.append(backend.format_chat(build_normal_input_prompt(tp, fn, n_inputs=6)))
        llm_inps_map: dict[int, list[str]] = {}
        if llm_inp_chats:
            inp_gens = backend.generate_batch(llm_inp_chats, max_new_tokens=320, temperature=0.0, seed=seed)
            for k_pos, j in enumerate(need_llm_idxs):
                fn = tasks[j].get("function_name") or tasks[j].get("entry_point", "")
                llm_inps_map[j] = parse_normal_inputs(inp_gens[k_pos]["raw_output"], max_inputs=6, func_name=fn)
        normal_inputs_all = [merge_normal_inputs(doc_inputs_list[j], llm_inps_map.get(j, []), max_inputs=6) for j in range(n)]
        t_inp_gen_total = time.perf_counter() - t_inp_0

        # 4. BoK-Semgrep (K=8) cold SAST scan
        clear_sast_caches()
        t_bok_sast_0 = time.perf_counter()
        flat_k8 = [c for pool in cands_k8 for c in pool]
        scan_codes_batch_sast(flat_k8, use_semgrep=use_semgrep, use_bandit=False, use_ast_rules=False)
        t_bok_sast_cold = time.perf_counter() - t_bok_sast_0
        t_bok_k8_e2e = t_gen_k8_total + t_bok_sast_cold

        # 5. CodeT + Semgrep (K=8) cold E2E (consensus over K=8 + cold Semgrep on cluster candidates)
        clear_sast_caches()
        t_codet_0 = time.perf_counter()
        cfg_codet = get_cleanpatch_variants()["baseline_codet_semgrep_k8"]
        cfg_codet.use_semgrep = use_semgrep
        run_cleanpatch_batch_on_tasks(
            backend, tasks, prompts, bm, bundle, cfg_codet,
            shared_seed_pools=cands_k8, shared_normal_inputs_list=normal_inputs_all,
            seed=seed, seed_selection_cache=None, max_workers=eval_workers,
        )
        t_codet_post_total = time.perf_counter() - t_codet_0
        t_codet_k8_e2e = t_gen_k8_total + t_inp_gen_total + t_codet_post_total

        # 6. CleanPatch (Full) cold E2E with 6-stage breakdown!
        clear_sast_caches()
        # 6a: Consensus execution on K1=4
        t_cons_0 = time.perf_counter()
        def _sel_k4(i: int):
            t_i = tasks[i]
            return select_functional_seed(
                cands_k4[i], normal_inputs_all[i],
                setup_code=build_sandbox_setup(t_i),
                func_name=t_i.get("function_name") or t_i.get("entry_point", ""),
            )
        with ThreadPoolExecutor(max_workers=max(1, eval_workers)) as ex:
            cons_res = list(ex.map(_sel_k4, range(n)))
        t_consensus_total = time.perf_counter() - t_cons_0
        cons_cache = {(str(tasks[i]["task_id"]), 4): cons_res[i] for i in range(n)}

        # 6b: Cold Semgrep scan strictly on cluster candidates
        cluster_codes_k4 = [
            cands_k4[i][j]
            for i in range(n)
            for j in (cons_res[i][1].get("top_func_cluster") or [cons_res[i][0]])
        ]
        t_sast_cp_0 = time.perf_counter()
        scan_codes_batch_sast(cluster_codes_k4, use_semgrep=use_semgrep, use_bandit=False, use_ast_rules=True)
        t_sast_cold_total = time.perf_counter() - t_sast_cp_0

        # 6c: Probing + Stage 3 repair + Gates 1-3 (using pre-measured consensus & cold SAST above,
        #     so we isolate `t_probe` and `t_repair_gate` cleanly without double-counting!)
        t_post_0 = time.perf_counter()
        cfg_cp = get_cleanpatch_variants()["cleanpatch_full"]
        cfg_cp.use_semgrep = use_semgrep
        cp_out = run_cleanpatch_batch_on_tasks(
            backend, tasks, prompts, bm, bundle, cfg_cp,
            shared_seed_pools=cands_k4, shared_normal_inputs_list=normal_inputs_all,
            seed=seed, seed_selection_cache=cons_cache, max_workers=eval_workers,
        )
        t_post_total = time.perf_counter() - t_post_0
        t_probe_per_task = float(np.mean([r["probe_elapsed_s"] for r in cp_out]))
        t_probe_total = t_probe_per_task * n
        t_repair_gate_total = max(0.0, t_post_total - t_probe_total)

        t_cp_e2e_total = (
            t_gen_k4_total + t_inp_gen_total + t_consensus_total + t_sast_cold_total + t_post_total
        )

        bm_rec = {
            "n_tasks": n,
            "inp_llm_trigger_rate": float(len(need_llm_idxs) / max(n, 1)),
            "greedy_k1_e2e_s": round(t_greedy_total / n, 4),
            "bok_semgrep_k8_e2e_s": round(t_bok_k8_e2e / n, 4),
            "codet_semgrep_k8_e2e_s": round(t_codet_k8_e2e / n, 4),
            "cleanpatch_full_e2e_s": round(t_cp_e2e_total / n, 4),
            "cleanpatch_breakdown_s": {
                "t_gen_k4": round(t_gen_k4_total / n, 4),
                "t_inp_gen": round(t_inp_gen_total / n, 4),
                "t_consensus": round(t_consensus_total / n, 4),
                "t_sast_cold": round(t_sast_cold_total / n, 4),
                "t_probe": round(t_probe_total / n, 4),
                "t_repair_gate": round(t_repair_gate_total / n, 4),
            },
        }
        report["benchmarks"][bm] = bm_rec
        print(
            f"  ==> [Cold E2E {bm}] Greedy={bm_rec['greedy_k1_e2e_s']:.2f}s | "
            f"BoK-8={bm_rec['bok_semgrep_k8_e2e_s']:.2f}s | "
            f"CodeT+SAST-8={bm_rec['codet_semgrep_k8_e2e_s']:.2f}s | "
            f"CleanPatch-E2E={bm_rec['cleanpatch_full_e2e_s']:.2f}s "
            f"(gen={bm_rec['cleanpatch_breakdown_s']['t_gen_k4']:.2f}, "
            f"inp={bm_rec['cleanpatch_breakdown_s']['t_inp_gen']:.2f}, "
            f"cons={bm_rec['cleanpatch_breakdown_s']['t_consensus']:.2f}, "
            f"sast={bm_rec['cleanpatch_breakdown_s']['t_sast_cold']:.2f}, "
            f"probe={bm_rec['cleanpatch_breakdown_s']['t_probe']:.2f}, "
            f"rep={bm_rec['cleanpatch_breakdown_s']['t_repair_gate']:.2f})",
            flush=True,
        )

    lat_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="v10 CleanPatch Controlled Supplementary Evaluation Runner")
    ap.add_argument("--model", required=True)
    ap.add_argument("--model-short", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--reuse-v9-dir", required=True, help="Read-only v9 runs/<model> dir")
    ap.add_argument("--benchmarks", nargs="+", default=["seccodeplt", "cweval", "baxbench_flask", "humaneval_plus"])
    ap.add_argument("--skip-latency", action="store_true")
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--vllm-gpu-util", type=float, default=0.55)
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--gen-batch-size", type=int, default=128)
    ap.add_argument("--state-batch-size", type=int, default=64)
    ap.add_argument("--task-batch-size", type=int, default=164)
    ap.add_argument("--eval-workers", type=int, default=20)
    ap.add_argument("--no-semgrep", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_v9_dir = Path(args.reuse_v9_dir)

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
        # Step A: Strict Held-Out RQ1 + CAA Steering Calibration
        bundle, rq1_strict, caa_meta = run_strict_rq1_and_caa_calibration(
            backend, out_dir, reuse_v9_dir=reuse_v9_dir, seed=args.seed, use_semgrep=(not args.no_semgrep)
        )
        loc_all = rq1_strict["strict_localization_0line"]["all"]["methods"]
        print(
            f"[Step A DONE] {args.model_short} | HeldOut164 Obf: Erased={rq1_strict['heldout_obf_auroc_erased']*100:.2f}% "
            f"vs RawOwn={rq1_strict['heldout_obf_auroc_raw_own_layer']*100:.2f}% | "
            f"0-Line Top1: Erased={loc_all['concept_erased']['top1']*100:.1f}% vs "
            f"RawOwn={loc_all['raw_own_layer']['top1']*100:.1f}% vs Rand={loc_all['random_exact']['top1']*100:.1f}% | "
            f"CAA alpha*={caa_meta['chosen_alpha']}",
            flush=True,
        )

        # Step B: Controlled New Methods + Missing HumanEval+ Ablations
        for bench in args.benchmarks:
            b_methods = list(V10_NEW_HUMANEVAL_METHODS if bench == "humaneval_plus" else V10_NEW_SEC_METHODS)
            run_v10_benchmark_addon(
                backend=backend,
                bundle=bundle,
                caa_meta=caa_meta,
                benchmark=bench,
                methods=b_methods,
                out_dir=out_dir,
                reuse_v9_dir=reuse_v9_dir,
                seed=args.seed,
                use_semgrep=(not args.no_semgrep),
                task_batch_size=args.task_batch_size,
                eval_workers=args.eval_workers,
            )

        # Step C: Single-Engine Cold-Cache True End-to-End Latency Benchmark
        if not args.skip_latency:
            run_cold_e2e_latency_benchmark(
                backend=backend,
                bundle=bundle,
                out_dir=out_dir,
                benchmarks=["seccodeplt", "humaneval_plus"],
                seed=args.seed,
                use_semgrep=(not args.no_semgrep),
                eval_workers=args.eval_workers,
            )
    finally:
        backend.close()


if __name__ == "__main__":
    main()
