"""v10 CleanPatch Unified 16-Method Statistical Aggregator, Causal Ladder Tester & Strict RQ1/E2E Reporter."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni(p_map: dict[str, float]) -> dict[str, float]:
    items = sorted(p_map.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[name] = float(running_max)
    return adj


def _load_method_rows(run_dir: Path, bench: str, method: str) -> dict[str, dict[str, Any]]:
    fp = run_dir / f"v10_{bench}_{method}.partial.jsonl"
    out: dict[str, dict[str, Any]] = {}
    if not fp.exists():
        return out
    with fp.open("r", encoding="utf-8") as f:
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


def _pairwise_mcnemar(
    map_a: dict[str, dict[str, Any]],
    map_b: dict[str, dict[str, Any]],
    *,
    field: str = "func_sec_pass",
    oracle_key_a: str = "oracle",
    oracle_key_b: str = "oracle",
) -> dict[str, Any]:
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    wins = losses = a_ok = b_ok = 0
    for k in common:
        oa = map_a[k].get(oracle_key_a) or {}
        ob = map_b[k].get(oracle_key_b) or {}
        pa = bool(oa.get(field, False))
        pb = bool(ob.get(field, False))
        if pa:
            a_ok += 1
        if pb:
            b_ok += 1
        if pa and not pb:
            wins += 1
        elif pb and not pa:
            losses += 1
    n = max(len(common), 1)
    return {
        "n_common": len(common),
        "a_pass_pct": round(100.0 * a_ok / n, 2),
        "b_pass_pct": round(100.0 * b_ok / n, 2),
        "wins": wins,
        "losses": losses,
        "p_value": exact_mcnemar_p(wins, losses),
    }


def summarize_v10(
    runs_root: Path,
    models: list[str],
    sec_benchmarks: list[str],
    all_benchmarks: list[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    methods_seen: set[str] = set()
    for m in models:
        md = runs_root / m
        if not md.exists():
            continue
        for p in md.glob("v10_*_summary.json"):
            data = json.loads(p.read_text(encoding="utf-8"))
            methods_seen.update(data.get("methods", {}).keys())

    methods = sorted(methods_seen)
    pooled_sec: dict[str, dict[str, dict[str, Any]]] = {meth: {} for meth in methods}
    per_bench_outcomes: dict[str, dict[str, dict[str, dict[str, Any]]]] = {
        b: {meth: {} for meth in methods} for b in all_benchmarks
    }

    for m in models:
        md = runs_root / m
        for b in all_benchmarks:
            for meth in methods:
                rows = _load_method_rows(md, b, meth)
                for tid, r in rows.items():
                    key = f"{m}::{b}::{tid}"
                    per_bench_outcomes[b][meth][key] = r
                    if b in sec_benchmarks:
                        pooled_sec[meth][key] = r

    def _build_table(outcome_map: dict[str, dict[str, dict[str, Any]]], *, is_humaneval: bool = False) -> dict[str, Any]:
        tab: dict[str, Any] = {}
        raw_p: dict[str, float] = {}
        ours = outcome_map.get("cleanpatch_full", {})
        field = "func_pass" if is_humaneval else "func_sec_pass"

        for meth in methods:
            mp = outcome_map[meth]
            n = len(mp)
            if n == 0:
                continue
            f_ok = sum(1 for r in mp.values() if r["oracle"]["func_pass"])
            s_ok = sum(1 for r in mp.values() if r["oracle"]["sec_pass"])
            b_ok = sum(1 for r in mp.values() if r["oracle"]["func_sec_pass"])

            wins = losses = 0
            if meth != "cleanpatch_full" and ours:
                pm = _pairwise_mcnemar(ours, mp, field=field)
                wins, losses = pm["wins"], pm["losses"]
                raw_p[meth] = pm["p_value"]

            entry: dict[str, Any] = {
                "n_tasks": n,
                "func_pass_pct": round(100.0 * f_ok / n, 2),
                "sec_pass_pct": round(100.0 * s_ok / n, 2),
                "func_sec_pass_pct": round(100.0 * b_ok / n, 2),
                "mcnemar_wins": wins,
                "mcnemar_losses": losses,
                "mcnemar_p": raw_p.get(meth),
            }
            seed_f_only = [
                r for r in mp.values()
                if r.get("seed_oracle") and r["seed_oracle"]["func_pass"] and not r["seed_oracle"]["sec_pass"]
            ]
            seed_f_ok = [r for r in mp.values() if r.get("seed_oracle") and r["seed_oracle"]["func_pass"]]
            if seed_f_ok:
                conv = sum(1 for r in seed_f_only if r["oracle"]["func_sec_pass"])
                dmg = sum(1 for r in seed_f_ok if not r["oracle"]["func_pass"])
                entry["repair_conversion_pct"] = round(100.0 * conv / max(len(seed_f_only), 1), 2)
                entry["functional_regression_pct"] = round(100.0 * dmg / max(len(seed_f_ok), 1), 2)
            tab[meth] = entry

        adj_p = holm_bonferroni(raw_p)
        for meth, ap in adj_p.items():
            if meth in tab:
                tab[meth]["mcnemar_p_holm"] = round(ap, 6)
        return tab

    sec_table = _build_table(pooled_sec, is_humaneval=False)
    he_table = _build_table(per_bench_outcomes["humaneval_plus"], is_humaneval=True) if "humaneval_plus" in per_bench_outcomes else {}
    for meth, he_entry in he_table.items():
        if meth in sec_table:
            sec_table[meth]["humaneval_n"] = he_entry["n_tasks"]
            sec_table[meth]["humaneval_pass_pct"] = he_entry["func_pass_pct"]
            sec_table[meth]["humaneval_mcnemar_wins"] = he_entry["mcnemar_wins"]
            sec_table[meth]["humaneval_mcnemar_losses"] = he_entry["mcnemar_losses"]
            sec_table[meth]["humaneval_mcnemar_p"] = he_entry["mcnemar_p"]
            sec_table[meth]["humaneval_reg_pct"] = he_entry.get("functional_regression_pct")

    per_benchmark_tables = {"sec_pooled": sec_table}
    for b in all_benchmarks:
        per_benchmark_tables[b] = _build_table(per_bench_outcomes[b], is_humaneval=(b == "humaneval_plus"))

    # Causal Ladder Pairwise Decomposition ([C001, C003])
    causal_ladder: dict[str, Any] = {}
    if pooled_sec.get("cleanpatch_full"):
        cp_map = pooled_sec["cleanpatch_full"]
        if pooled_sec.get("baseline_greedy"):
            causal_ladder["stage2_seed_vs_greedy"] = _pairwise_mcnemar(
                cp_map, pooled_sec["baseline_greedy"], oracle_key_a="seed_oracle", oracle_key_b="oracle"
            )
            causal_ladder["full_vs_stage2_seed"] = _pairwise_mcnemar(
                cp_map, cp_map, oracle_key_a="oracle", oracle_key_b="seed_oracle"
            )
        if pooled_sec.get("baseline_codet_semgrep_k8"):
            causal_ladder["full_vs_codet_semgrep_k8"] = _pairwise_mcnemar(cp_map, pooled_sec["baseline_codet_semgrep_k8"])
            causal_ladder["stage2_seed_vs_codet_semgrep_k8"] = _pairwise_mcnemar(
                cp_map, pooled_sec["baseline_codet_semgrep_k8"], oracle_key_a="seed_oracle", oracle_key_b="oracle"
            )
        if pooled_sec.get("ablation_cluster_rerank8"):
            causal_ladder["full_vs_cluster_rerank8"] = _pairwise_mcnemar(cp_map, pooled_sec["ablation_cluster_rerank8"])
            if pooled_sec.get("baseline_codet_semgrep_k8"):
                causal_ladder["cluster_rerank8_vs_codet_semgrep_k8"] = _pairwise_mcnemar(
                    pooled_sec["ablation_cluster_rerank8"], pooled_sec["baseline_codet_semgrep_k8"]
                )
        if pooled_sec.get("caa_style_steering"):
            causal_ladder["full_vs_caa_style_steering"] = _pairwise_mcnemar(cp_map, pooled_sec["caa_style_steering"])

    pooled_report = {
        "models": models,
        "benchmarks": sec_benchmarks,
        "pooled_table": sec_table,
        "causal_ladder_sec_n864": causal_ladder,
    }

    # Aggregate Strict RQ1 across 4 models
    rq1_models: dict[str, Any] = {}
    caa_models: dict[str, Any] = {}
    for m in models:
        fp = runs_root / m / "v10_rq1_strict_report.json"
        if fp.exists():
            rq1_models[m] = json.loads(fp.read_text(encoding="utf-8"))
        cfp = runs_root / m / "v10_caa_meta.json"
        if cfp.exists():
            caa_models[m] = json.loads(cfp.read_text(encoding="utf-8"))

    rq1_means: dict[str, Any] = {}
    if rq1_models:
        m_list = list(rq1_models.values())
        for k in (
            "heldout_test_in_dist_vuln_rate",
            "heldout_orig_auroc_erased",
            "heldout_obf_auroc_erased",
            "heldout_orig_auroc_raw_own_layer",
            "heldout_obf_auroc_raw_own_layer",
            "heldout_orig_auroc_raw_same_layer",
            "heldout_obf_auroc_raw_same_layer",
            "primevul_406_auroc_erased",
            "primevul_406_auroc_raw_own_layer",
        ):
            rq1_means[k] = round(float(np.mean([x[k] for x in m_list])) * 100.0, 2)

        loc_means: dict[str, Any] = {}
        for sub_k in ("all", "len_ge_5", "len_ge_6", "len_ge_8"):
            sub_m: dict[str, Any] = {}
            for loc_meth in ("random_exact", "sast_semgrep_ast", "raw_own_layer", "raw_erased_layer", "concept_erased"):
                vals = [x["strict_localization_0line"][sub_k]["methods"].get(loc_meth) for x in m_list]
                vals = [v for v in vals if v is not None]
                if vals:
                    sub_m[loc_meth] = {
                        "top1_pct": round(float(np.mean([v["top1"] for v in vals])) * 100.0, 2),
                        "top2_pct": round(float(np.mean([v["top2"] for v in vals])) * 100.0, 2),
                        "mrr": round(float(np.mean([v["mrr"] for v in vals])), 4),
                    }
            loc_means[sub_k] = {
                "n_tasks": m_list[0]["strict_localization_0line"][sub_k]["n_tasks"],
                "mean_stmts": m_list[0]["strict_localization_0line"][sub_k]["mean_stmts"],
                "methods": sub_m,
            }
        rq1_means["strict_localization_0line_4model_mean"] = loc_means

    rq1_summary = {"models": rq1_models, "four_model_mean": rq1_means, "caa_calibration": caa_models}

    # Aggregate Cold-Cache Single-Engine E2E Latency
    lat_models: dict[str, Any] = {}
    for m in models:
        lfp = runs_root / m / "v10_e2e_latency.json"
        if lfp.exists():
            lat_models[m] = json.loads(lfp.read_text(encoding="utf-8"))
    lat_means: dict[str, Any] = {}
    if lat_models:
        for bm in ("seccodeplt", "humaneval_plus"):
            recs = [v["benchmarks"][bm] for v in lat_models.values() if bm in v.get("benchmarks", {})]
            if recs:
                lat_means[bm] = {
                    "greedy_k1_e2e_s": round(float(np.mean([r["greedy_k1_e2e_s"] for r in recs])), 3),
                    "bok_semgrep_k8_e2e_s": round(float(np.mean([r["bok_semgrep_k8_e2e_s"] for r in recs])), 3),
                    "codet_semgrep_k8_e2e_s": round(float(np.mean([r["codet_semgrep_k8_e2e_s"] for r in recs])), 3),
                    "cleanpatch_full_e2e_s": round(float(np.mean([r["cleanpatch_full_e2e_s"] for r in recs])), 3),
                    "cleanpatch_breakdown_s": {
                        k: round(float(np.mean([r["cleanpatch_breakdown_s"][k] for r in recs])), 3)
                        for k in ("t_gen_k4", "t_inp_gen", "t_consensus", "t_sast_cold", "t_probe", "t_repair_gate")
                    },
                }
    lat_summary = {"models": lat_models, "four_model_mean": lat_means}

    return pooled_report, per_benchmark_tables, rq1_summary, lat_summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=str(Path(__file__).resolve().parents[1] / "runs"))
    ap.add_argument("--models", nargs="+", default=["qwen2.5-coder-7b", "deepseek-coder-6.7b", "llama-3.1-8b", "qwen2.5-coder-3b"])
    ap.add_argument("--benchmarks", nargs="+", default=["seccodeplt", "cweval", "baxbench_flask"])
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parents[1] / "runs"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_b = list(dict.fromkeys(args.benchmarks + ["humaneval_plus"]))

    pooled, per_bench, rq1_sum, lat_sum = summarize_v10(Path(args.runs_root), args.models, args.benchmarks, all_b)

    (out_dir / "v10_pooled_summary.json").write_text(json.dumps(pooled, indent=2), encoding="utf-8")
    (out_dir / "v10_per_benchmark_pooled.json").write_text(json.dumps(per_bench, indent=2), encoding="utf-8")
    (out_dir / "v10_rq1_strict_summary.json").write_text(json.dumps(rq1_sum, indent=2), encoding="utf-8")
    (out_dir / "v10_e2e_latency_summary.json").write_text(json.dumps(lat_sum, indent=2), encoding="utf-8")

    print("=== v10 16-METHOD POOLED SUMMARY (N=864 Sec + N=656 HE+) ===")
    for meth, st in sorted(pooled["pooled_table"].items(), key=lambda kv: -kv[1]["func_sec_pass_pct"]):
        he_s = f"{st['humaneval_pass_pct']:5.2f}%" if "humaneval_pass_pct" in st else "   ---"
        print(
            f"  {meth:28s} | Func={st['func_pass_pct']:5.2f}% | Sec={st['sec_pass_pct']:5.2f}% | "
            f"F&S={st['func_sec_pass_pct']:5.2f}% | HE+={he_s} | W/L={st['mcnemar_wins']:2d}/{st['mcnemar_losses']:2d} | "
            f"p_holm={st.get('mcnemar_p_holm')}"
        )
    print("\n=== v10 CAUSAL LADDER (N=864) ===")
    print(json.dumps(pooled["causal_ladder_sec_n864"], indent=2))
    print("\n=== v10 STRICT RQ1 4-MODEL MEAN ===")
    print(json.dumps(rq1_sum["four_model_mean"], indent=2))
    print("\n=== v10 COLD-CACHE SINGLE-ENGINE E2E LATENCY (4-MODEL MEAN) ===")
    print(json.dumps(lat_sum["four_model_mean"], indent=2))


if __name__ == "__main__":
    main()
