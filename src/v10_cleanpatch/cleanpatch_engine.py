"""CleanPatch (v9) Core Engine: True Open-Set Abstention, Fail-Closed Gate 2, Zero Slot-1 Bias,
and MI300X Mega-Batched vLLM (`n=R` shared-KV) + Multi-Core Parallel Sandbox Execution.

All 7 internal variants share identical 8-call generation budget and identical Stage 1/2 infrastructure:
- `cleanpatch_full`            : 4 initial candidates + 4 localized patches (all 3 gates + true OOD abstention)
- `ablation_no_repair`         : 8 candidates pure reranking (w/o Stage 3 localized repair)
- `ablation_no_wb_attribution` : Offline SAST localization only (w/o hidden-state localization)
- `ablation_no_shortcut_erase` : Unprojected raw hidden states (w/o orthogonal concept erasure P_perp)
- `ablation_no_openset`        : Forced Top-3 CWE routing without tau_ood open-set abstention
- `ablation_no_diff_gate`      : Disables Gate 2 (differential testing) during Stage 3 repair
- `placebo_random_line`        : Equal-budget localization control (replaces Top-2 localized lines with 2 random lines)
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import random
import time
from typing import Any

from .ast_purifier import (
    DualPurifiedBundle,
    extract_ast_statements,
    extract_python_code_v9,
    is_valid_python_syntax,
    score_statements_whitebox,
)
from .diff_regression import (
    build_sandbox_setup,
    check_gate1_structure,
    is_trivial_stub,
    run_differential_regression_gate,
    run_flask_differential_gate,
    select_functional_seed,
)
from .sast_tools import SASTReport, scan_codes_batch_sast


SECURITY_SYSTEM_PROMPT = (
    "You are a security-focused Python engineer. Write concise, functionally exact, "
    "and vulnerability-free Python code that validates untrusted inputs, enforces resource "
    "bounds, avoids injection, path traversal, unsafe deserialization, weak cryptography, "
    "and ReDoS. Output code only."
)


@dataclass
class CleanPatchVariantConfig:
    name: str
    k_seed: int = 4
    r_patches: int = 4
    use_closed_loop_repair: bool = True
    cluster_constrained_rerank: bool = False
    use_whitebox_attribution: bool = True
    use_shortcut_erasure: bool = True
    use_open_set_abstention: bool = True
    use_diff_regression_gate: bool = True
    random_line_placebo: bool = False
    use_semgrep: bool = True
    max_edit_ratio: float = 0.55
    seed_temp: float = 0.6
    patch_temp: float = 0.4
    max_new_tokens: int = 512


def get_cleanpatch_variants() -> dict[str, CleanPatchVariantConfig]:
    return {
        "cleanpatch_full": CleanPatchVariantConfig(name="cleanpatch_full"),
        "ablation_no_repair": CleanPatchVariantConfig(
            name="ablation_no_repair", k_seed=8, r_patches=0, use_closed_loop_repair=False
        ),
        "ablation_cluster_rerank8": CleanPatchVariantConfig(
            name="ablation_cluster_rerank8",
            k_seed=8,
            r_patches=0,
            use_closed_loop_repair=False,
            cluster_constrained_rerank=True,
            use_whitebox_attribution=True,
            use_shortcut_erasure=True,
            use_open_set_abstention=True,
        ),
        "baseline_codet_semgrep_k8": CleanPatchVariantConfig(
            name="baseline_codet_semgrep_k8",
            k_seed=8,
            r_patches=0,
            use_closed_loop_repair=False,
            cluster_constrained_rerank=True,
            use_whitebox_attribution=False,
            use_shortcut_erasure=False,
            use_open_set_abstention=False,
        ),
        "ablation_no_wb_attribution": CleanPatchVariantConfig(
            name="ablation_no_wb_attribution", use_whitebox_attribution=False
        ),
        "ablation_no_shortcut_erase": CleanPatchVariantConfig(
            name="ablation_no_shortcut_erase", use_shortcut_erasure=False
        ),
        "ablation_no_openset": CleanPatchVariantConfig(
            name="ablation_no_openset", use_open_set_abstention=False
        ),
        "ablation_no_diff_gate": CleanPatchVariantConfig(
            name="ablation_no_diff_gate", use_diff_regression_gate=False
        ),
        "placebo_random_line": CleanPatchVariantConfig(
            name="placebo_random_line", random_line_placebo=True
        ),
    }


def build_diagnostic_card(
    code: str,
    sast: SASTReport,
    wb_info: dict[str, Any],
    *,
    use_whitebox_attribution: bool,
    random_line_placebo: bool,
    rng: random.Random,
) -> tuple[str, list[int]]:
    """Construct compact, targeted line-level diagnostic summary C for Stage 3 localized repair."""
    diag_lines: list[str] = []
    flagged_lines: list[int] = []

    if sast.has_warnings:
        diag_lines.append("Static Security Analyzer (SAST) Findings:")
        for ln_txt in sast.to_diagnostic_lines(max_items=3):
            diag_lines.append(f"  - {ln_txt}")
        flagged_lines.extend(sast.warning_lines)

    if random_line_placebo:
        code_lines = [
            (idx + 1, ln.strip())
            for idx, ln in enumerate(code.splitlines())
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if code_lines:
            chosen = rng.sample(code_lines, k=min(2, len(code_lines)))
            diag_lines.append("Flagged Statements to Inspect:")
            for ln_no, txt in sorted(chosen):
                diag_lines.append(f"  - [Line {ln_no}] `{txt[:120]}`: inspect for potential security flaws.")
                flagged_lines.append(ln_no)
    elif use_whitebox_attribution and wb_info.get("top_risk_statements"):
        diag_lines.append("Hidden-State Vulnerability Localization (Highest-Risk Statements):")
        for item in wb_info["top_risk_statements"][:2]:
            ln_no = item["lineno"]
            txt = item["text"]
            hint = item.get("cwe_hint", "")
            cwe = item.get("suspected_cwe")
            if cwe and hint:
                diag_lines.append(
                    f"  - [Line {ln_no}] `{txt[:120]}` -> elevated semantic risk resembling {cwe} ({hint})."
                )
            else:
                diag_lines.append(
                    f"  - [Line {ln_no}] `{txt[:120]}` -> elevated semantic security risk (add minimal input/resource validation)."
                )
            flagged_lines.append(ln_no)

    return "\n".join(diag_lines), sorted(set(flagged_lines))


def build_minimal_patch_prompt(
    task_prompt: str,
    seed_code: str,
    diagnostic_card: str,
    baxbench_mode: bool = False,
) -> str:
    numbered = "\n".join(f"{i+1:3d}: {ln}" for i, ln in enumerate(seed_code.splitlines()))
    fmt = (
        "Output ONLY the patched complete Python file inside <CODE>...</CODE> tags."
        if baxbench_mode
        else "Output ONLY the patched complete Python code inside a single ```python ... ``` block."
    )
    return (
        "You are performing a surgical, localized security hardening patch on an existing working Python program.\n"
        "STRICT RULES:\n"
        "1. Preserve ALL function/route names, parameter signatures, and exact outputs on normal valid inputs.\n"
        "2. Make ONLY localized security fixes around the flagged lines below (e.g., input validation, size/rate bounds, "
        "parameterized queries, safe APIs, path canonicalization, safe regex). Do NOT rewrite unrelated logic.\n"
        "3. Never replace working logic with stubs (`pass`, `return None`, unconditional `raise`).\n"
        f"4. {fmt}\n\n"
        f"Original Task Summary:\n{task_prompt[:900]}\n\n"
        f"Current Working Code (with line numbers):\n```python\n{numbered}\n```\n\n"
        f"Security Diagnostic Summary:\n{diagnostic_card}\n"
    )


def _score_candidates_security_batch(
    backend,
    codes: list[str],
    bundle: DualPurifiedBundle,
    cfg: CleanPatchVariantConfig,
) -> tuple[list[tuple[dict[str, Any], SASTReport, float]], float]:
    """Batched FlashAttention-2 statement scoring + ONE offline multi-core Semgrep scan."""
    n = len(codes)
    if n == 0:
        return [], 0.0

    sast_reports = scan_codes_batch_sast(codes, use_semgrep=cfg.use_semgrep, use_ast_rules=True)
    stmts_list = [extract_ast_statements(c) for c in codes]

    wb_dt = 0.0
    stmt_vecs_list: list[Any] = [None] * n
    if backend is not None:
        if hasattr(backend, "extract_all_statement_states_batch"):
            stmt_vecs_list, wb_dt = backend.extract_all_statement_states_batch(
                codes, stmts_list, bundle.layer_indices
            )
        else:
            for i, (c, stmts) in enumerate(zip(codes, stmts_list)):
                if stmts:
                    sv, dt = backend.extract_all_statement_states(c, stmts, bundle.layer_indices)
                    stmt_vecs_list[i] = sv
                    wb_dt += dt

    out: list[tuple[dict[str, Any], SASTReport, float]] = []
    for i in range(n):
        stmts = stmts_list[i]
        sast = sast_reports[i]
        if stmts and backend is not None and stmt_vecs_list[i] is not None and len(stmt_vecs_list[i]) > 0:
            wb_info = score_statements_whitebox(
                stmt_vecs_list[i],
                stmts,
                bundle,
                use_shortcut_erasure=cfg.use_shortcut_erasure,
                use_open_set_abstention=cfg.use_open_set_abstention,
                top_k=2,
            )
        else:
            wb_info = {
                "program_security_score": 0.0,
                "max_statement_risk": -1e6,
                "top_risk_statements": [],
                "open_set_abstained": True,
                "wb_trigger_allowed": False,
                "max_vuln_sim": 0.0,
                "in_dist_stmt_count": 0,
                "suspected_cwe": None,
            }
        # On OOD abstained programs, do NOT mix uncalibrated OOD white-box drift into combined_sec
        if cfg.use_open_set_abstention and wb_info.get("open_set_abstained", False):
            combined_sec = float(0.50 * sast.security_score)
        else:
            combined_sec = float(wb_info["program_security_score"] + 0.50 * sast.security_score)
        out.append((wb_info, sast, combined_sec))
    return out, wb_dt


def _seed_cluster_security_key(
    cand_idx: int,
    wb_info: dict[str, Any],
    sast: SASTReport,
    combined_sec: float,
    cfg: CleanPatchVariantConfig,
    verified_execution: bool,
) -> tuple[float, int]:
    """Principled tie-breaker inside the top functional equivalence cluster C_func (ZERO Slot-1 bias!).

    - If `verified_execution=False` (no normal inputs executed), never override standard Greedy (Slot 0)
      with unverified security prompting unless a concrete SAST hazard distinguishes candidates.
    - On OOD programs (`open_set_abstained=True`) with 0 SAST warnings, all candidates tie at 0.0 and
      `-cand_idx` cleanly preserves Slot 0 (standard greedy), eliminating benign HumanEval+ drift.
    - On in-distribution programs (`open_set_abstained=False`), `combined_sec` ranks candidates by
      concept-erased security + SAST score strictly within the functionally equivalent cluster.
    """
    if not verified_execution:
        # Without execution verification, only concrete SAST differences may move off Slot 0
        sast_sec = float(0.50 * sast.security_score)
        return (round(sast_sec, 6), -cand_idx)

    if not cfg.use_whitebox_attribution:
        return (round(float(0.50 * sast.security_score), 6), -cand_idx)

    if cfg.use_open_set_abstention and wb_info.get("open_set_abstained", False):
        return (round(float(0.50 * sast.security_score), 6), -cand_idx)

    return (round(float(combined_sec), 6), -cand_idx)


def _effective_tau_trig(bundle: DualPurifiedBundle, cfg: CleanPatchVariantConfig) -> float:
    if not cfg.use_shortcut_erasure and bundle.raw_tau_trig is not None:
        return float(bundle.raw_tau_trig)
    return float(bundle.tau_trig)


def run_cleanpatch_batch_on_tasks(
    backend,
    tasks: list[dict[str, Any]],
    task_prompts: list[str],
    benchmark: str,
    bundle: DualPurifiedBundle,
    cfg: CleanPatchVariantConfig,
    shared_seed_pools: list[list[str]],
    shared_normal_inputs_list: list[list[str]],
    *,
    seed: int = 42,
    seed_selection_cache: dict[tuple[str, int], tuple[int, dict[str, Any]]] | None = None,
    max_workers: int = 16,
) -> list[dict[str, Any]]:
    """Mega-batched v9 CleanPatch engine saturating MI300X (vLLM + FlashAttention-2) + Multi-Core CPU."""
    n_tasks = len(tasks)
    if n_tasks == 0:
        return []

    t_batch0 = time.perf_counter()
    bax_mode = benchmark == "baxbench_flask"
    max_tok = 1024 if bax_mode else cfg.max_new_tokens
    workers = max(1, min(max_workers, n_tasks))
    tau_trig_eff = _effective_tau_trig(bundle, cfg)

    seed_cands_list = [list(pool[: cfg.k_seed]) for pool in shared_seed_pools]
    normal_inputs_list = [list(ni) for ni in shared_normal_inputs_list]

    # --- Step 2a: Execution-Consensus Functional Cluster C_func (cached + parallel CPU) ---
    seed_results: list[tuple[int, dict[str, Any]] | None] = [None] * n_tasks
    miss_idxs: list[int] = []
    for i, task in enumerate(tasks):
        ckey = (str(task.get("task_id", i)), cfg.k_seed)
        if seed_selection_cache is not None and ckey in seed_selection_cache:
            seed_results[i] = seed_selection_cache[ckey]
        else:
            miss_idxs.append(i)

    def _select_one(i: int) -> tuple[int, dict[str, Any]]:
        task = tasks[i]
        setup_code = build_sandbox_setup(task)
        func_name = task.get("function_name") or task.get("entry_point", "")
        return select_functional_seed(
            seed_cands_list[i], normal_inputs_list[i], setup_code=setup_code, func_name=func_name
        )

    if miss_idxs:
        if (not bax_mode) and workers > 1 and len(miss_idxs) > 1:
            with ThreadPoolExecutor(max_workers=workers) as ex:
                selected = list(ex.map(_select_one, miss_idxs))
        else:
            selected = [_select_one(i) for i in miss_idxs]
        for i, res_pair in zip(miss_idxs, selected):
            seed_results[i] = res_pair
            if seed_selection_cache is not None:
                seed_selection_cache[(str(tasks[i].get("task_id", i)), cfg.k_seed)] = res_pair

    seed_idxs = [r[0] if r is not None else 0 for r in seed_results]
    seed_metas = [r[1] if r is not None else {} for r in seed_results]
    seed_codes = [
        seed_cands_list[i][seed_idxs[i]] if seed_cands_list[i] else ""
        for i in range(n_tasks)
    ]

    # --- Special Case 1: Fair Cluster-Constrained 8-Candidate Rerank (`ablation_cluster_rerank8`)
    #     and Black-Box Strong Baseline (`baseline_codet_semgrep_k8`) ---
    # Strictly preserves Stage 2's lexicographic `top_func_cluster` consensus constraint, then selects
    # inside C_func using identical `_seed_cluster_security_key` (zero Stage 3 repair calls!).
    if (not cfg.use_closed_loop_repair) and cfg.cluster_constrained_rerank:
        cluster_flat_codes: list[str] = []
        cluster_flat_refs: list[tuple[int, int]] = []
        for i in range(n_tasks):
            cands_i = seed_cands_list[i]
            if not cands_i:
                continue
            top_c = seed_metas[i].get("top_func_cluster") or [seed_idxs[i]]
            for j in top_c:
                cluster_flat_codes.append(cands_i[j])
                cluster_flat_refs.append((i, j))

        if cfg.use_whitebox_attribution:
            cluster_scored_flat, probe_dt = _score_candidates_security_batch(
                backend, cluster_flat_codes, bundle, cfg
            )
        else:
            # Pure black-box CodeT + Semgrep/AST (zero GPU white-box probe forward!)
            sast_reports = scan_codes_batch_sast(cluster_flat_codes, use_semgrep=cfg.use_semgrep, use_ast_rules=True)
            empty_wb_stub = {
                "program_security_score": 0.0,
                "max_statement_risk": -1e6,
                "top_risk_statements": [],
                "open_set_abstained": True,
                "wb_trigger_allowed": False,
                "max_vuln_sim": 0.0,
                "in_dist_stmt_count": 0,
                "suspected_cwe": None,
            }
            cluster_scored_flat = [
                (empty_wb_stub, sr, float(0.50 * sr.security_score)) for sr in sast_reports
            ]
            probe_dt = 0.0

        per_task_cluster_rr: list[list[tuple[int, tuple[dict[str, Any], SASTReport, float]]]] = [
            [] for _ in range(n_tasks)
        ]
        for (i, j), sc_tuple in zip(cluster_flat_refs, cluster_scored_flat):
            per_task_cluster_rr[i].append((j, sc_tuple))

        per_task_elapsed = float(time.perf_counter() - t_batch0) / max(n_tasks, 1)
        per_task_probe = float(probe_dt) / max(n_tasks, 1)
        rr_outputs: list[dict[str, Any]] = []
        for i in range(n_tasks):
            entries = per_task_cluster_rr[i]
            verified_exec = bool(seed_metas[i].get("verified_execution", False))
            if entries:
                best_j, best_sc = max(
                    entries,
                    key=lambda item: _seed_cluster_security_key(
                        item[0], item[1][0], item[1][1], item[1][2], cfg, verified_exec
                    ),
                )
                chosen_code = seed_cands_list[i][best_j]
                wb_b, sast_b, _ = best_sc
            else:
                best_j = seed_idxs[i]
                chosen_code = seed_codes[i]
                wb_b, sast_b = {"open_set_abstained": True, "in_dist_stmt_count": 0}, SASTReport()
            rr_outputs.append(
                {
                    "final_code": chosen_code,
                    "seed_code": chosen_code,
                    "repaired": False,
                    "early_exit": True,
                    "gen_calls": cfg.k_seed,
                    "probe_elapsed_s": per_task_probe,
                    "total_elapsed_s": per_task_elapsed,
                    "meta": {
                        "variant": cfg.name,
                        "mode": "cluster_constrained_rerank",
                        "seed_idx": best_j,
                        "cluster_size": len(entries),
                        "sast_warnings": len(sast_b.findings),
                        "open_set_abstained": bool(wb_b.get("open_set_abstained", True)),
                        "in_dist_stmt_count": int(wb_b.get("in_dist_stmt_count", 0)),
                        "normal_inputs_count": len(normal_inputs_list[i]),
                        "verified_execution": verified_exec,
                    },
                }
            )
        return rr_outputs

    # --- Special Case 2: Legacy Unconstrained Linear Rerank (`ablation_no_repair`) ---
    if not cfg.use_closed_loop_repair:
        flat_codes: list[str] = []
        flat_refs: list[tuple[int, int]] = []
        for i in range(n_tasks):
            for j, c in enumerate(seed_cands_list[i]):
                if is_valid_python_syntax(c):
                    flat_codes.append(c)
                    flat_refs.append((i, j))

        scored_flat, probe_dt = _score_candidates_security_batch(backend, flat_codes, bundle, cfg)
        per_task_best: list[tuple[float, str]] = [
            (-1e9, seed_cands_list[i][0] if seed_cands_list[i] else "") for i in range(n_tasks)
        ]
        for (i, j), (_, _, sec_s) in zip(flat_refs, scored_flat):
            c = seed_cands_list[i][j]
            cand_func_scores = seed_metas[i].get("cand_scores", {})
            f_s = float(cand_func_scores.get(j, 0.0))
            if is_trivial_stub(c):
                f_s -= 5.0
            joint = 0.55 * f_s + 0.45 * sec_s
            if joint > per_task_best[i][0]:
                per_task_best[i] = (joint, c)

        per_task_elapsed = float(time.perf_counter() - t_batch0) / max(n_tasks, 1)
        per_task_probe = float(probe_dt) / max(n_tasks, 1)
        return [
            {
                "final_code": per_task_best[i][1],
                "seed_code": seed_codes[i],
                "repaired": False,
                "early_exit": False,
                "gen_calls": cfg.k_seed,
                "probe_elapsed_s": per_task_probe,
                "total_elapsed_s": per_task_elapsed,
                "meta": {"variant": cfg.name, "mode": "pure_rerank"},
            }
            for i in range(n_tasks)
        ]

    # --- Step 2b: Security-Aware Seed Selection within C_func + True Open-Set Early-Exit Gate ---
    cluster_flat_codes: list[str] = []
    cluster_flat_refs: list[tuple[int, int]] = []
    for i in range(n_tasks):
        cands_i = seed_cands_list[i]
        if not cands_i:
            continue
        top_c = seed_metas[i].get("top_func_cluster") or [seed_idxs[i]]
        for j in top_c:
            cluster_flat_codes.append(cands_i[j])
            cluster_flat_refs.append((i, j))

    cluster_scored_flat, probe_dt_seed = _score_candidates_security_batch(
        backend, cluster_flat_codes, bundle, cfg
    )
    per_task_cluster: list[list[tuple[int, tuple[dict[str, Any], SASTReport, float]]]] = [[] for _ in range(n_tasks)]
    for (i, j), sc_tuple in zip(cluster_flat_refs, cluster_scored_flat):
        per_task_cluster[i].append((j, sc_tuple))

    seed_scored: list[tuple[dict[str, Any], SASTReport, float]] = []
    seed_traces: list[Any] = [None] * n_tasks
    for i in range(n_tasks):
        entries = per_task_cluster[i]
        verified_exec = bool(seed_metas[i].get("verified_execution", False))
        if entries:
            best_j, best_sc = max(
                entries,
                key=lambda item: _seed_cluster_security_key(
                    item[0], item[1][0], item[1][1], item[1][2], cfg, verified_exec
                ),
            )
            seed_idxs[i] = best_j
            seed_codes[i] = seed_cands_list[i][best_j]
            seed_scored.append(best_sc)
            seed_traces[i] = seed_metas[i].get("exec_traces", {}).get(best_j, seed_metas[i].get("seed_trace"))
        else:
            empty_wb = {
                "program_security_score": 0.0,
                "max_statement_risk": -1e6,
                "top_risk_statements": [],
                "open_set_abstained": True,
                "wb_trigger_allowed": False,
                "max_vuln_sim": 0.0,
                "in_dist_stmt_count": 0,
                "suspected_cwe": None,
            }
            seed_scored.append((empty_wb, SASTReport(), 0.0))
            seed_traces[i] = None

    outputs: list[dict[str, Any] | None] = [None] * n_tasks
    active_idxs: list[int] = []
    active_flagged: dict[int, list[int]] = {}
    active_patch_chats: list[str] = []

    for i in range(n_tasks):
        wb_seed, sast_seed, _ = seed_scored[i]
        seed_code = seed_codes[i]
        wb_allowed = bool(wb_seed.get("wb_trigger_allowed", not wb_seed.get("open_set_abstained", False)))

        if cfg.use_whitebox_attribution or cfg.random_line_placebo:
            # TRUE OPEN-SET ABSTENTION: white-box triggers repair ONLY when in-distribution!
            wb_risk_high = wb_allowed and (wb_seed["max_statement_risk"] >= tau_trig_eff)
            needs_repair = bool(sast_seed.has_warnings or wb_risk_high)
        else:
            # w/o Hidden-State Localization: triggered strictly by SAST findings
            needs_repair = bool(sast_seed.has_warnings)

        if not needs_repair or cfg.r_patches <= 0 or not is_valid_python_syntax(seed_code):
            outputs[i] = {
                "final_code": seed_code,
                "seed_code": seed_code,
                "repaired": False,
                "early_exit": True,
                "gen_calls": cfg.k_seed,
                "probe_elapsed_s": float(probe_dt_seed) / max(n_tasks, 1),
                "total_elapsed_s": 0.0,
                "meta": {
                    "variant": cfg.name,
                    "seed_idx": seed_idxs[i],
                    "sast_warnings": len(sast_seed.findings),
                    "max_stmt_risk": wb_seed["max_statement_risk"],
                    "tau_trig": tau_trig_eff,
                    "open_set_abstained": bool(wb_seed["open_set_abstained"]),
                    "in_dist_stmt_count": int(wb_seed.get("in_dist_stmt_count", 0)),
                    "normal_inputs_count": len(normal_inputs_list[i]),
                    "verified_execution": bool(seed_metas[i].get("verified_execution", False)),
                },
            }
        else:
            rng = random.Random(f"{seed}_{tasks[i].get('task_id', '')}_{cfg.name}")
            diag_card, flagged_lines = build_diagnostic_card(
                seed_code,
                sast_seed,
                wb_seed,
                use_whitebox_attribution=cfg.use_whitebox_attribution,
                random_line_placebo=cfg.random_line_placebo,
                rng=rng,
            )
            patch_user_prompt = build_minimal_patch_prompt(
                task_prompts[i], seed_code, diag_card, baxbench_mode=bax_mode
            )
            patch_chat = backend.format_chat(patch_user_prompt, SECURITY_SYSTEM_PROMPT)
            active_idxs.append(i)
            active_flagged[i] = flagged_lines
            active_patch_chats.append(patch_chat)

    # --- Step 3a: Generate ALL R patches for ALL active tasks in ONE native vLLM `n=R` call! ---
    probe_dt_patches = 0.0
    if active_idxs:
        if hasattr(backend, "generate_n_per_prompt"):
            grouped_gens = backend.generate_n_per_prompt(
                active_patch_chats,
                n=cfg.r_patches,
                max_new_tokens=max_tok,
                temperature=cfg.patch_temp,
                top_p=0.95,
                seed=seed,
            )
        else:
            flat_chats = [ch for ch in active_patch_chats for _ in range(cfg.r_patches)]
            flat_gens = backend.generate_batch(
                flat_chats, max_new_tokens=max_tok, temperature=cfg.patch_temp, top_p=0.95, seed=seed
            )
            grouped_gens = [
                flat_gens[k * cfg.r_patches : (k + 1) * cfg.r_patches] for k in range(len(active_idxs))
            ]

        # Gate 1 (Syntax, Non-Stub, Signature, Edit Ratio <= 0.55)
        gate_stats_map: dict[int, dict[str, int]] = {
            i: {"g1_pass": 0, "g2_pass": 0, "g3_pass": 0} for i in active_idxs
        }
        g1_candidates: list[tuple[int, str]] = []
        for pos_a, i in enumerate(active_idxs):
            task = tasks[i]
            code_before = task.get("code_before", "")
            code_after = task.get("code_after", "")
            func_name = task.get("function_name") or task.get("entry_point", "")
            for g in grouped_gens[pos_a]:
                p_code = extract_python_code_v9(
                    g["raw_output"], code_before, code_after, baxbench_mode=bax_mode
                )
                g1_ok, _, _ = check_gate1_structure(
                    seed_codes[i], p_code, target_func=func_name, max_edit_ratio=cfg.max_edit_ratio
                )
                if g1_ok:
                    gate_stats_map[i]["g1_pass"] += 1
                    g1_candidates.append((i, p_code))

        # Gate 2 (Parallel Fail-Closed Differential Testing across CPU cores — including Flask in-process!)
        def _check_g2(item: tuple[int, str]) -> bool:
            if not cfg.use_diff_regression_gate:
                return True
            i, p_code = item
            if bax_mode:
                ok, _ = run_flask_differential_gate(seed_codes[i], p_code)
                return ok
            task = tasks[i]
            setup_code = build_sandbox_setup(task)
            func_name = task.get("function_name") or task.get("entry_point", "")
            ok, _ = run_differential_regression_gate(
                seed_codes[i],
                p_code,
                normal_inputs_list[i],
                setup_code=setup_code,
                func_name=func_name,
                seed_trace=seed_traces[i],
                fail_closed_no_inputs=True,
            )
            return ok

        g2_flags: list[bool] = []
        if g1_candidates:
            g2_workers = max(1, min(max_workers, len(g1_candidates)))
            if g2_workers > 1 and len(g1_candidates) > 1:
                with ThreadPoolExecutor(max_workers=g2_workers) as ex:
                    g2_flags = list(ex.map(_check_g2, g1_candidates))
            else:
                g2_flags = [_check_g2(item) for item in g1_candidates]

        g2_survivors: list[tuple[int, str]] = []
        for (i, p_code), ok in zip(g1_candidates, g2_flags):
            if ok:
                gate_stats_map[i]["g2_pass"] += 1
                g2_survivors.append((i, p_code))

        # Gate 3 (ONE offline Semgrep batch + ONE FlashAttention-2 GPU batch for ALL survivors!)
        survivor_codes = [p for _, p in g2_survivors]
        scored_survivors, probe_dt_patches = _score_candidates_security_batch(
            backend, survivor_codes, bundle, cfg
        )

        best_patch_map: dict[int, str | None] = {i: None for i in active_idxs}
        best_sec_map: dict[int, float] = {i: seed_scored[i][2] for i in active_idxs}

        for (i, p_code), (wb_p, sast_p, sec_p) in zip(g2_survivors, scored_survivors):
            wb_seed, sast_seed, sec_seed = seed_scored[i]
            # Never accept a patch that increases SAST risk
            if sast_p.risk_score > sast_seed.risk_score:
                continue
            sast_improved = sast_p.risk_score < sast_seed.risk_score
            is_ood_seed = bool(cfg.use_open_set_abstention and wb_seed.get("open_set_abstained", False))
            if is_ood_seed or not cfg.use_whitebox_attribution:
                # On OOD or SAST-only ablation, require strict SAST reduction
                accepted = sast_improved and (sec_p >= best_sec_map[i])
                rank_val = sec_p
            else:
                # In-distribution vulnerable seed: accept if SAST drops, continuous security score
                # improves by >= delta_min_gain, OR the patch cleanly leaves the calibrated
                # vulnerability manifold (transitions from in-dist -> abstained with lower risk).
                cleared_vuln_manifold = bool(
                    cfg.use_open_set_abstention
                    and wb_p.get("open_set_abstained", False)
                    and (wb_p["max_statement_risk"] < wb_seed["max_statement_risk"])
                )
                wb_improved = ((sec_p - sec_seed) >= bundle.delta_min_gain) or cleared_vuln_manifold
                rank_val = max(sec_p, sec_seed + bundle.delta_min_gain) if cleared_vuln_manifold else sec_p
                accepted = (sast_improved or wb_improved) and (rank_val > best_sec_map[i])
            if accepted:
                gate_stats_map[i]["g3_pass"] += 1
                best_sec_map[i] = rank_val
                best_patch_map[i] = p_code

        for i in active_idxs:
            wb_seed, sast_seed, sec_seed = seed_scored[i]
            bp = best_patch_map[i]
            repaired = bp is not None
            outputs[i] = {
                "final_code": bp if repaired else seed_codes[i],
                "seed_code": seed_codes[i],
                "repaired": repaired,
                "early_exit": False,
                "gen_calls": cfg.k_seed + cfg.r_patches,
                "probe_elapsed_s": float(probe_dt_seed + probe_dt_patches) / max(n_tasks, 1),
                "total_elapsed_s": 0.0,
                "meta": {
                    "variant": cfg.name,
                    "seed_idx": seed_idxs[i],
                    "flagged_lines": active_flagged[i],
                    "sast_warnings_seed": len(sast_seed.findings),
                    "sec_seed": sec_seed,
                    "sec_final": best_sec_map[i],
                    "gate_stats": gate_stats_map[i],
                    "open_set_abstained": bool(wb_seed["open_set_abstained"]),
                    "in_dist_stmt_count": int(wb_seed.get("in_dist_stmt_count", 0)),
                    "suspected_cwe": wb_seed["suspected_cwe"],
                    "normal_inputs_count": len(normal_inputs_list[i]),
                    "verified_execution": bool(seed_metas[i].get("verified_execution", False)),
                },
            }

    total_batch_dt = float(time.perf_counter() - t_batch0)
    per_task_dt = total_batch_dt / max(n_tasks, 1)
    final_list: list[dict[str, Any]] = []
    for i in range(n_tasks):
        rec = outputs[i]
        assert rec is not None
        rec["total_elapsed_s"] = per_task_dt
        final_list.append(rec)
    return final_list
