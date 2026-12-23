"""Rebuild the three results plots from archived aggregate files."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
V10_RESULTS_DIR = REPO_ROOT / "results"
V9_DIAG_PATH = REPO_ROOT / "results" / "v9_root_cause_diagnostics.json"
FIG_DIR = REPO_ROOT / "figures_out"
TAB_DIR = REPO_ROOT / "tables_out"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TAB_DIR.mkdir(parents=True, exist_ok=True)

MODELS = ["qwen2.5-coder-7b", "deepseek-coder-6.7b", "llama-3.1-8b", "qwen2.5-coder-3b"]
MODEL_SHORT = {
    "qwen2.5-coder-7b": "Qwen2.5-7B",
    "deepseek-coder-6.7b": "DeepSeek-6.7B",
    "llama-3.1-8b": "Llama-3.1-8B",
    "qwen2.5-coder-3b": "Qwen2.5-3B",
}
MODEL_FULL = {
    "qwen2.5-coder-7b": "Qwen2.5-Coder-7B",
    "deepseek-coder-6.7b": "DeepSeek-Coder-6.7B",
    "llama-3.1-8b": "Llama-3.1-8B",
    "qwen2.5-coder-3b": "Qwen2.5-Coder-3B",
}

# Approved v8 IEEE TSE palette (print-safe contrast, <=3 primary hues)
NAVY = "#1F4E79"       # Primary IEEE Deep Navy
STEEL = "#6D9BC3"      # Secondary Steel Blue
CORAL = "#C85A4A"      # Muted Coral-Red for regressions / obfuscation drops
SLATE = "#94A3B8"      # Neutral Cool Slate
LIGHT_SLATE = "#CBD5E1"
DARK_EDGE = "#1F2937"
GRID_COL = "#D1D5DB"

# Exact v8 rcParams preserved verbatim
mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.size": 8.2,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "legend.fontsize": 7.2,
    "axes.linewidth": 0.7,
    "hatch.linewidth": 0.55,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "figure.dpi": 300,
})


def load_all_results():
    pooled = json.loads((V10_RESULTS_DIR / "v10_pooled_summary.json").read_text(encoding="utf-8"))
    per_bench = json.loads((V10_RESULTS_DIR / "v10_per_benchmark_pooled.json").read_text(encoding="utf-8"))
    rq1 = json.loads((V10_RESULTS_DIR / "v10_rq1_strict_summary.json").read_text(encoding="utf-8"))
    latency = json.loads((V10_RESULTS_DIR / "v10_e2e_latency_summary.json").read_text(encoding="utf-8"))
    diag = json.loads(V9_DIAG_PATH.read_text(encoding="utf-8"))
    per_mb = {}
    for m in MODELS:
        per_mb[m] = {}
        for b in ["seccodeplt", "cweval", "baxbench_flask", "humaneval_plus"]:
            per_mb[m][b] = json.loads((V10_RESULTS_DIR / m / f"v10_{b}_summary.json").read_text(encoding="utf-8"))
    return pooled, per_bench, rq1, latency, diag, per_mb


def style_axes(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.7)
        sp.set_color(DARK_EDGE)
    ax.tick_params(direction="out", top=False, right=False, length=2.8, width=0.65, colors=DARK_EDGE)
    ax.grid(axis="y", linestyle="--", linewidth=0.45, color=GRID_COL, alpha=0.8)
    ax.set_axisbelow(True)


def save_fig(fig, stem: str):
    for ext in ("pdf", "svg", "png"):
        kw = {"bbox_inches": "tight", "pad_inches": 0.04}
        if ext == "png":
            kw["dpi"] = 300
        fig.savefig(FIG_DIR / f"{stem}.{ext}", **kw)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Strict Held-Out RQ1 (164 Pairs, Independent Raw Layers + 0-Line Loc)
# ---------------------------------------------------------------------------
def build_fig2_rq1(rq1):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.65), gridspec_kw={"width_ratios": [1.30, 1.05]})

    labels = ["Qwen2.5\n7B", "DeepSeek\n6.7B", "Llama-3.1\n8B", "Qwen2.5\n3B"]
    x = np.arange(len(MODELS))
    w = 0.19

    raw_orig = [rq1["models"][m]["heldout_orig_auroc_raw_own_layer"] * 100 for m in MODELS]
    raw_obf = [rq1["models"][m]["heldout_obf_auroc_raw_own_layer"] * 100 for m in MODELS]
    pur_orig = [rq1["models"][m]["heldout_orig_auroc_erased"] * 100 for m in MODELS]
    pur_obf = [rq1["models"][m]["heldout_obf_auroc_erased"] * 100 for m in MODELS]

    ax1.bar(x - 1.5 * w, raw_orig, w, label="Raw Own-Layer (Orig)", color="#DCE3EB", edgecolor=DARK_EDGE, linewidth=0.6)
    ax1.bar(x - 0.5 * w, raw_obf, w, label="Raw Own-Layer (4-Obf)", color=CORAL, edgecolor=DARK_EDGE, linewidth=0.6, hatch="///")
    ax1.bar(x + 0.5 * w, pur_orig, w, label="Concept-Erased (Orig)", color=STEEL, edgecolor=DARK_EDGE, linewidth=0.6)
    ax1.bar(x + 1.5 * w, pur_obf, w, label="Concept-Erased (4-Obf)", color=NAVY, edgecolor=DARK_EDGE, linewidth=0.6)

    halo = dict(boxstyle="square,pad=0.06", fc="white", ec="none", alpha=0.84)
    for i in range(len(MODELS)):
        gain_obf = pur_obf[i] - raw_obf[i]
        ax1.text(
            x[i] + 1.5 * w, pur_obf[i] + 1.1, f"{gain_obf:+.1f}",
            ha="center", va="bottom", fontsize=6.1,
            color=NAVY if gain_obf >= 0 else CORAL, fontweight="bold", bbox=halo,
        )

    m_rb = rq1["four_model_mean"]["heldout_obf_auroc_raw_own_layer"]
    m_pb = rq1["four_model_mean"]["heldout_obf_auroc_erased"]
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.4)
    ax1.set_ylim(50, 99)
    ax1.set_ylabel("Held-Out AUROC (%, N=164)")
    ax1.set_title(f"(a) AUROC after Rewriting: Erased ({m_pb:.1f}%) vs. Raw ({m_rb:.1f}%)", pad=6)
    style_axes(ax1)
    ax1.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.95, borderpad=0.28, handlelength=1.25, columnspacing=0.6, fontsize=6.1,
    )

    # Panel (b): Strict 0-Line Exact-Diff Statement Localization vs Exact Random & SAST
    loc_mean = rq1["four_model_mean"]["strict_localization_0line_4model_mean"]
    groups = [
        ("Top-1\nAll (162)", loc_mean["all"]["methods"], "top1_pct"),
        ("Top-2\nAll (162)", loc_mean["all"]["methods"], "top2_pct"),
        ("Top-1\nLen$\\geq$5 (48)", loc_mean["len_ge_5"]["methods"], "top1_pct"),
        ("Top-2\nLen$\\geq$5 (48)", loc_mean["len_ge_5"]["methods"], "top2_pct"),
    ]
    xg = np.arange(len(groups))
    w2 = 0.26

    sast_v = [g[1]["sast_semgrep_ast"][g[2]] for g in groups]
    raw_v = [g[1]["raw_own_layer"][g[2]] for g in groups]
    er_v = [g[1]["concept_erased"][g[2]] for g in groups]
    rnd_v = [g[1]["random_exact"][g[2]] for g in groups]

    ax2.bar(xg - w2, sast_v, w2, label="SAST (Semgrep+AST)", color="#DCE3EB", edgecolor=DARK_EDGE, linewidth=0.6, hatch="\\\\\\")
    ax2.bar(xg, raw_v, w2, label="Raw (Own Layer)", color=STEEL, edgecolor=DARK_EDGE, linewidth=0.6, hatch="///")
    ax2.bar(xg + w2, er_v, w2, label="Concept-Erased (Ours)", color=NAVY, edgecolor=DARK_EDGE, linewidth=0.6)

    for i in range(len(groups)):
        # Exact analytic random baseline horizontal bar per group
        ax2.plot(
            [xg[i] - 1.55 * w2, xg[i] + 1.55 * w2], [rnd_v[i], rnd_v[i]],
            color=CORAL, linestyle="--", linewidth=1.25,
            label="Exact Random" if i == 0 else None, zorder=6,
        )
        ax2.text(
            xg[i] + w2, er_v[i] + 1.4, f"{er_v[i]:.1f}%",
            ha="center", va="bottom", fontsize=6.1, color=NAVY, fontweight="bold",
        )
        if abs(rnd_v[i] - sast_v[i]) < 5.5:
            ax2.text(
                xg[i] - w2, sast_v[i] * 0.48, f"{sast_v[i]:.1f}",
                ha="center", va="center", fontsize=5.1, color=DARK_EDGE, fontweight="medium", zorder=8,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.96),
            )
        else:
            ax2.text(
                xg[i] - w2, sast_v[i] + 1.2, f"{sast_v[i]:.1f}",
                ha="center", va="bottom", fontsize=5.6, color=DARK_EDGE,
            )

    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=6.8)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Exact 0-Line Hit Rate (%)")
    ax2.set_title("(b) Reference Edit Localization (4-Model Mean)", pad=6)
    style_axes(ax2)
    ax2.legend(
        loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.95, borderpad=0.28, fontsize=5.9, columnspacing=0.55, handlelength=1.2,
    )

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig2_rq1_obfuscation")


# ---------------------------------------------------------------------------
# Figure 3: RQ2 Main Pooled Func&Sec (9 Methods) + Pareto Security vs Benign
# ---------------------------------------------------------------------------
def build_fig3_main_and_tradeoff(pooled, per_bench):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.32, 1.0]})

    methods = [
        ("cleanpatch_full", "CleanPatch\n(Ours)", NAVY, ""),
        ("baseline_codet_semgrep_k8", "CodeT+\nSem.(8)", STEEL, "..."),
        ("scode_tse26", "SCoDE\n(adapt.)", STEEL, "///"),
        ("caa_style_steering", "CAA-\nstyle", "#B8CCE0", "xxx"),
        ("security_prompting", "Sec.\nPrompt", CORAL, "\\\\\\"),
        ("baseline_greedy", "Greedy", "#CBD5E1", ""),
        ("bok_semgrep", "BoK-\nSem.", "#CBD5E1", ""),
        ("promsec_ccs24", "PromSec\n(adapt.)", "#CBD5E1", ""),
        ("self_refine_neurips23", "Self-\nRefine", "#CBD5E1", ""),
    ]
    pt = pooled["pooled_table"]
    vals = [pt[k]["func_sec_pass_pct"] for k, _, _, _ in methods]
    x = np.arange(len(methods))
    for i, (k, lbl, col, hat) in enumerate(methods):
        ax1.bar(x[i], vals[i], 0.60, color=col, edgecolor=DARK_EDGE, linewidth=0.62, hatch=hat)
        ph = pt[k].get("mcnemar_p_holm")
        star = ""
        if ph is not None and ph < 0.01:
            star = "**"
        elif ph is not None and ph < 0.05:
            star = "*"
        ax1.text(
            x[i], vals[i] + 0.25, f"{vals[i]:.2f}{star}",
            ha="center", va="bottom", fontsize=5.8,
            fontweight="bold" if i == 0 else "normal",
            color=NAVY if i == 0 else DARK_EDGE,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in methods], fontsize=6.1)
    ax1.set_ylim(0, 12.8)
    ax1.set_ylabel("Pooled Func&Sec@1 (%, N=864)")
    ax1.set_title("(a) Joint Pass Rates (** $p_{\\mathrm{holm}}<0.01$, * $<0.05$)", pad=6)
    style_axes(ax1)

    # Panel (b): Pooled Security Func&Sec@1 (N=864) vs HumanEval+ Change vs Greedy (N=656)
    he_greedy = float(per_bench["humaneval_plus"]["baseline_greedy"]["func_pass_pct"])
    sec_greedy = float(pt["baseline_greedy"]["func_sec_pass_pct"])

    # Subtle shaded Pareto-improvement region (dx >= 0 and y >= sec_greedy)
    ax2.axvspan(0.0, 6.4, ymin=(sec_greedy - 6.0) / (12.4 - 6.0), ymax=1.0, color="#EFF6FF", alpha=0.68, zorder=0)
    ax2.axvline(0.0, color="#64748B", linestyle="--", linewidth=0.75)
    ax2.axhline(sec_greedy, color="#94A3B8", linestyle=":", linewidth=0.7)

    points = [
        ("baseline_greedy", "Greedy", "o", "#FFFFFF", DARK_EDGE, (-42, 8), True),
        ("bok_semgrep", "BoK-Sem.", "s", LIGHT_SLATE, DARK_EDGE, (6, -15), True),
        ("promsec_ccs24", "PromSec (adapt.)", "^", LIGHT_SLATE, DARK_EDGE, (-62, -16), True),
        ("self_refine_neurips23", "Self-Refine", "v", "#FFFFFF", "#475569", (-46, -3), False),
        ("security_prompting", "SecPrompt", "D", CORAL, DARK_EDGE, (6, 4), False),
        ("scode_tse26", "SCoDE (adapt.)", "P", STEEL, DARK_EDGE, (-24, 9), False),
        ("caa_style_steering", "CAA-style", "X", "#B8CCE0", DARK_EDGE, (-56, 3), True),
        ("baseline_codet_semgrep_k8", "CodeT+Sem.(8)", "h", STEEL, DARK_EDGE, (-82, -12), True),
        ("ablation_cluster_rerank8", "CP-Select\n(Rerank-8)", "p", "#FFFFFF", NAVY, (-44, 13), True),
        ("cleanpatch_full", "CP-Repair\n(Full)", "*", NAVY, DARK_EDGE, (-68, -4), True),
    ]
    for k, lbl, mk, fc, ec, offset, use_arrow in points:
        sc = float(pt[k]["func_sec_pass_pct"])
        he = float(per_bench["humaneval_plus"][k]["func_pass_pct"])
        dx = he - he_greedy
        ms = 140 if mk == "*" else (56 if k == "ablation_cluster_rerank8" else 42)
        ax2.scatter([dx], [sc], marker=mk, s=ms, facecolor=fc, edgecolor=ec, linewidth=0.85, zorder=5)
        ap = dict(arrowstyle="-", color="#64748B", lw=0.55, shrinkA=0, shrinkB=4) if use_arrow else None
        ax2.annotate(
            lbl, (dx, sc), xytext=offset, textcoords="offset points", arrowprops=ap,
            fontsize=6.0,
            fontweight="bold" if k in ("cleanpatch_full", "ablation_cluster_rerank8") else "normal",
            color=NAVY if k in ("cleanpatch_full", "ablation_cluster_rerank8") else (
                CORAL if k == "security_prompting" else DARK_EDGE
            ),
        )

    ax2.set_xlim(-14.5, 6.4)
    ax2.set_ylim(6.0, 12.4)
    ax2.set_xlabel("HumanEval+ Change vs. Greedy (pp)")
    ax2.set_ylabel("Pooled Security Func&Sec@1 (%)")
    ax2.set_title("(b) Joint Pass Rate and HumanEval+", pad=6)
    style_axes(ax2)
    ax2.grid(axis="x", linestyle="--", linewidth=0.45, color=GRID_COL, alpha=0.8)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig3_main_and_benign_tradeoff")


# ---------------------------------------------------------------------------
# Figure 4: Ablations (incl. Fair Cluster-R8) + RQ5 Open-Set
# ---------------------------------------------------------------------------
def build_fig4_ablation_and_diagnostics(pooled, diag):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.30, 1.0]})

    variants = [
        ("cleanpatch_full", "CP-\nRepair"),
        ("ablation_cluster_rerank8", "CP-\nSelect"),
        ("placebo_random_line", "Random\nControl"),
        ("ablation_no_openset", "w/o\nOpenSet"),
        ("ablation_no_shortcut_erase", "w/o\nErasure"),
        ("ablation_no_wb_attribution", "w/o\nProbe"),
        ("ablation_no_diff_gate", "w/o Diff.\nTest"),
        ("ablation_no_repair", "Linear\nRerank"),
    ]
    pt = pooled["pooled_table"]
    x = np.arange(len(variants))
    fs_vals = [pt[k]["func_sec_pass_pct"] for k, _ in variants]
    reg_vals = [pt[k].get("functional_regression_pct", 0.0) or 0.0 for k, _ in variants]

    w = 0.36
    ax1.bar(x - w / 2, fs_vals, w, label="Pooled Func&Sec@1 (%)", color=NAVY, edgecolor=DARK_EDGE, linewidth=0.6)
    ax1_r = ax1.twinx()
    ax1_r.bar(x + w / 2, reg_vals, w, label="Func. Regression (%)", color=CORAL, edgecolor=DARK_EDGE, linewidth=0.6, hatch="///", alpha=0.88)

    for i, (k, _) in enumerate(variants):
        ph = pt[k].get("mcnemar_p_holm")
        pr = pt[k].get("mcnemar_p")
        mark = ""
        if ph is not None and ph < 0.05:
            mark = "*"
        elif pr is not None and pr < 0.01:
            mark = "\u2020"
        ax1.text(
            x[i] - w / 2, fs_vals[i] + 0.14, f"{fs_vals[i]:.1f}{mark}",
            ha="center", va="bottom", fontsize=5.8, color=NAVY,
            fontweight="bold" if i in (0, 1) else "normal",
        )
        ax1_r.text(
            x[i] + w / 2, reg_vals[i] + 0.55, f"{reg_vals[i]:.1f}",
            ha="center", va="bottom", fontsize=5.8, color=CORAL,
            fontweight="bold" if i in (6, 7) else "normal",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([v[1] for v in variants], fontsize=6.1)
    ax1.set_ylim(7.2, 12.2)
    ax1_r.set_ylim(0, 26.5)
    ax1.set_ylabel("Pooled Func&Sec@1 (%)", color=NAVY)
    ax1_r.set_ylabel("Functional Regression Rate (%)", color=CORAL)
    ax1.set_title("(a) Ablations (* $p_{\\mathrm{holm}}<0.05$, $\\dagger\\,p<0.01$)", pad=6)
    style_axes(ax1)
    ax1_r.spines["right"].set_color(CORAL)
    ax1_r.spines["right"].set_linewidth(0.7)
    ax1_r.tick_params(axis="y", colors=CORAL, labelsize=7.3, direction="out", length=2.8, width=0.65)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1_r.get_legend_handles_labels()
    ax1.legend(
        h1 + h2, l1 + l2, loc="upper left", frameon=True, facecolor="white",
        edgecolor="#CBD5E1", framealpha=0.95, fontsize=6.1, borderpad=0.28,
    )

    # Panel (b): RQ5 Open-Set Selectivity & Benign Early-Exit Rate across 4 Models
    xm = np.arange(len(MODELS))
    scp_indist = [
        (1.0 - diag["models"][m]["seccodeplt"]["open_set_abstained"] / diag["models"][m]["seccodeplt"]["n_tasks"]) * 100
        for m in MODELS
    ]
    he_ood = [
        (diag["models"][m]["humaneval_plus"]["open_set_abstained"] / diag["models"][m]["humaneval_plus"]["n_tasks"]) * 100
        for m in MODELS
    ]
    he_ee = [
        (diag["models"][m]["humaneval_plus"]["early_exit"] / diag["models"][m]["humaneval_plus"]["n_tasks"]) * 100
        for m in MODELS
    ]

    w2 = 0.25
    ax2.bar(xm - w2, scp_indist, w2, label="SeCodePLT In-Dist (%)", color=NAVY, edgecolor=DARK_EDGE, linewidth=0.6)
    ax2.bar(xm, he_ood, w2, label="HumanEval+ Abstain (%)", color=STEEL, edgecolor=DARK_EDGE, linewidth=0.6)
    ax2.bar(xm + w2, he_ee, w2, label="HumanEval+ Early-Exit (%)", color="#DCE3EB", edgecolor=DARK_EDGE, linewidth=0.6, hatch="///")

    for i in range(len(MODELS)):
        ax2.text(
            xm[i] - w2 - 0.03, scp_indist[i] + 1.8, f"{scp_indist[i]:.0f}%",
            ha="center", va="bottom", fontsize=6.0, color=NAVY, fontweight="bold",
        )
        ax2.text(
            xm[i] + 0.08, he_ood[i] + 2.0, f"{he_ood[i]:.1f}%",
            ha="center", va="bottom", fontsize=5.9, color=DARK_EDGE,
        )

    ax2.set_xticks(xm)
    ax2.set_xticklabels(["Qwen2.5\n7B", "DeepSeek\n6.7B", "Llama-3.1\n8B", "Qwen2.5\n3B"], fontsize=7.1)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("Task Rate (%)")
    ax2.set_title("(b) RQ5 Abstention and Early Exit", pad=6)
    style_axes(ax2)
    ax2.legend(
        loc="upper center", ncol=1, frameon=True, facecolor="white", edgecolor="#CBD5E1",
        framealpha=0.95, fontsize=6.0, borderpad=0.26, handlelength=1.3,
    )

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig4_ablation_and_diagnostics")


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    pooled, per_bench, rq1, latency, diag, per_mb = load_all_results()
    build_fig2_rq1(rq1)
    build_fig3_main_and_tradeoff(pooled,per_bench)
    build_fig4_ablation_and_diagnostics(pooled,diag)
