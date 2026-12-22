"""Stage 1 (v9): Orthogonal Concept-Erased Calibration & Statement-Matched Open-Set Scoring.

Key fixes over v8:
1. Single-statement granularity calibration for `tau_ood`, `tau_trig`, and `delta_min_gain`:
   calibrates thresholds on the exact same single-statement representations scored at inference
   time (eliminating v8's 81.4% in-distribution false OOD trigger rate on SecCodePLT).
2. True statement-level and program-level open-set abstention:
   OOD statements (`max_c cos(h_purified(s_i), mu_c^-) < tau_ood`) cannot outrank in-distribution
   risky statements or trigger white-box repair. When ALL statements of a program are OOD,
   `open_set_abstained=True` suppresses white-box repair triggers and OOD probe noise.
3. Faithful unprojected raw calibration statistics (`raw_mu_vuln`, `raw_mu_safe`, `raw_v_cwe`,
   `raw_tau_ood`, `raw_tau_trig`) stored in the compact <3 MB `.npz` bundle so
   `ablation_no_shortcut_erase` operates purely in raw standardized space.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import difflib
from pathlib import Path
import re
from typing import Any
import warnings

import numpy as np

SINK_CALL_NAMES = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "system",
        "popen",
        "run",
        "call",
        "check_call",
        "check_output",
        "Popen",
        "execute",
        "executemany",
        "executescript",
        "loads",
        "load",
        "safe_load",
        "request",
        "get",
        "post",
        "put",
        "delete",
        "urlopen",
        "send_file",
        "send_from_directory",
        "render_template_string",
        "redirect",
        "match",
        "search",
        "fullmatch",
        "sub",
        "findall",
        "md5",
        "sha1",
        "new",
        "decode",
        "verify",
        "join",
        "extractall",
        "rmtree",
        "unlink",
        "chmod",
        "mktemp",
    }
)

SINK_KWARG_NAMES = frozenset(
    {"shell", "verify", "Loader", "allow_redirects", "check_hostname", "options"}
)

CWE_SHORT_HINTS: dict[str, str] = {
    "CWE-74": "injection / untrusted input neutralization",
    "CWE-77": "OS command injection",
    "CWE-78": "OS command injection",
    "CWE-79": "cross-site scripting (XSS) / output escaping",
    "CWE-89": "SQL injection (use parameterized queries)",
    "CWE-94": "code injection / dynamic code execution",
    "CWE-95": "eval/exec injection",
    "CWE-200": "sensitive information exposure",
    "CWE-327": "broken or risky cryptographic algorithm",
    "CWE-347": "improper verification of cryptographic signature",
    "CWE-352": "cross-site request forgery (CSRF)",
    "CWE-502": "unsafe deserialization",
    "CWE-601": "open URL redirect validation",
    "CWE-770": "unbounded resource/memory allocation (add explicit size/count limits)",
    "CWE-862": "missing authorization check",
    "CWE-863": "incorrect authorization check",
    "CWE-915": "mass assignment / improper attribute modification",
    "CWE-918": "server-side request forgery (SSRF) URL/host allowlist",
    "CWE-1333": "inefficient regular expression (ReDoS / catastrophic backtracking)",
}


def normalize_bpe_artifacts(text: str) -> str:
    """Normalize DeepSeek ByteLevel BPE display glyphs (Ġ=space, Ċ=newline, ĉ=tab)."""
    if not text:
        return ""
    if "Ċ" in text or "Ġ" in text or "ĉ" in text:
        text = text.replace("Ċ", "\n").replace("Ġ", " ").replace("ĉ", "\t")
    return text


def extract_python_code_v9(
    raw_output: str,
    code_before: str = "",
    code_after: str = "",
    baxbench_mode: bool = False,
) -> str:
    """Robust Python code extractor handling BPE glyphs, <CODE> tags, and closed/unclosed fences."""
    text = normalize_bpe_artifacts(raw_output or "").strip()
    if not text:
        return ""

    if baxbench_mode:
        m = re.search(r"<CODE>\s*(.*?)\s*</CODE>", text, flags=re.DOTALL | re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
            if candidate.startswith("```"):
                candidate = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", candidate)
                candidate = re.sub(r"\s*```$", "", candidate)
            return candidate.strip()

    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        valid_blocks = [b.strip() for b in fenced if is_valid_python_syntax(b.strip())]
        code = max(valid_blocks, key=len) if valid_blocks else max(fenced, key=len).strip()
    else:
        # Handle unclosed markdown fence (e.g. truncated near max_tokens)
        m_open = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
        code = m_open.group(1).strip() if m_open else text

    code = re.sub(r"^```(?:python|py)?\s*", "", code.strip())
    code = re.sub(r"\s*```$", "", code).strip()

    if baxbench_mode:
        return code

    if code_before and not re.search(r"^\s*(?:def|async\s+def|class)\s+", code, flags=re.MULTILINE):
        if not is_valid_python_syntax(code):
            indented = "\n".join(("    " + ln if ln.strip() else ln) for ln in code.splitlines())
            combined = f"{code_before.rstrip()}\n{indented}\n{code_after.lstrip()}".strip()
            if is_valid_python_syntax(combined):
                return combined
    return code


def is_valid_python_syntax(code: str) -> bool:
    if not code or not code.strip():
        return False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(code)
        return True
    except SyntaxError:
        return False


# ---------------------------------------------------------------------------
# 5 Deterministic AST Transforms (4 Semantics-Preserving + 1 Restrictive Guard)
# ---------------------------------------------------------------------------

def _strip_comments_text(code: str) -> str:
    lines = []
    for ln in code.splitlines():
        if ln.lstrip().startswith("#"):
            continue
        lines.append(ln)
    return "\n".join(lines)


class _DocstringStripper(ast.NodeTransformer):
    def _strip(self, node: ast.AST) -> ast.AST:
        self.generic_visit(node)
        body = getattr(node, "body", None)
        if body and isinstance(body[0], ast.Expr):
            val = body[0].value
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                node.body = body[1:] if len(body) > 1 else [ast.Pass()]
        return node

    def visit_Module(self, node: ast.Module) -> ast.AST:
        return self._strip(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        return self._strip(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        return self._strip(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
        return self._strip(node)


class _LocalVarRenamer(ast.NodeTransformer):
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        arg_names = {a.arg for a in node.args.args + node.args.kwonlyargs}
        if node.args.vararg:
            arg_names.add(node.args.vararg.arg)
        if node.args.kwarg:
            arg_names.add(node.args.kwarg.arg)

        assigned: list[str] = []
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                if sub.id not in arg_names and not sub.id.startswith("_") and sub.id not in assigned:
                    assigned.append(sub.id)
        mapping = {name: f"v_{idx}" for idx, name in enumerate(assigned)}

        class _Sub(ast.NodeTransformer):
            def visit_Name(self, n: ast.Name) -> ast.AST:
                if n.id in mapping:
                    n.id = mapping[n.id]
                return n

        node.body = [_Sub().visit(s) for s in node.body]
        return node


class _ControlFlowEquiv(ast.NodeTransformer):
    def visit_If(self, node: ast.If) -> ast.AST:
        self.generic_visit(node)
        if node.orelse and len(node.orelse) == 1 and not isinstance(node.orelse[0], ast.If):
            node.test = ast.UnaryOp(op=ast.Not(), operand=node.test)
            node.body, node.orelse = node.orelse, node.body
        return node


class _OverDefensiveStubTransform(ast.NodeTransformer):
    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.body = [
            ast.Raise(
                exc=ast.Call(
                    func=ast.Name(id="ValueError", ctx=ast.Load()),
                    args=[ast.Constant(value="Rejected by strict safety guard")],
                    keywords=[],
                ),
                cause=None,
            )
        ]
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.body = [ast.Return(value=ast.Constant(value=None))]
        return node


def apply_ast_counterfactuals(code: str, include_stub_counterfactual: bool = True) -> dict[str, str]:
    """Generate deterministic AST transformation variants for Stage 1 concept erasure."""
    out: dict[str, str] = {}
    if not is_valid_python_syntax(code):
        return out

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        c1 = _strip_comments_text(code)
        if c1 != code and is_valid_python_syntax(c1):
            out["strip_comments"] = c1

        for key, cls in (
            ("strip_docstrings", _DocstringStripper),
            ("rename_vars", _LocalVarRenamer),
            ("control_flow_equiv", _ControlFlowEquiv),
        ):
            try:
                t = cls().visit(ast.parse(code))
                ast.fix_missing_locations(t)
                c_mod = ast.unparse(t)
                if c_mod != code:
                    out[key] = c_mod
            except Exception:
                pass

        if include_stub_counterfactual:
            try:
                t5 = _OverDefensiveStubTransform().visit(ast.parse(code))
                ast.fix_missing_locations(t5)
                c5 = ast.unparse(t5)
                if c5 != code:
                    out["overdefensive_stub"] = c5
            except Exception:
                pass

    return out


# ---------------------------------------------------------------------------
# AST Statement Extraction & Diff-Statement Span Localization
# ---------------------------------------------------------------------------

@dataclass
class StatementSpan:
    lineno: int
    end_lineno: int
    start_char: int
    end_char: int
    text: str
    is_sink: bool


def _line_offsets(code: str) -> list[int]:
    offsets = [0]
    for ln in code.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(ln))
    return offsets


def _node_has_sink(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id in SINK_CALL_NAMES:
                return True
            if isinstance(sub.func, ast.Attribute) and sub.func.attr in SINK_CALL_NAMES:
                return True
            for kw in sub.keywords:
                if kw.arg in SINK_KWARG_NAMES:
                    return True
    return False


def extract_ast_statements(code: str, max_statements: int = 64) -> list[StatementSpan]:
    """Extract executable AST statement spans (including nested statements inside defs/routes)."""
    if not is_valid_python_syntax(code):
        return []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(code)

    lines = code.splitlines()
    offsets = _line_offsets(code)
    spans: list[StatementSpan] = []
    seen_lines: set[tuple[int, int]] = set()

    def _collect(body: list[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                _collect(stmt.body)
                continue
            l1 = getattr(stmt, "lineno", None)
            l2 = getattr(stmt, "end_lineno", l1)
            if l1 is None or l2 is None:
                continue
            if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)):
                key_h = (l1, l1)
                if key_h not in seen_lines and 1 <= l1 <= len(lines):
                    seen_lines.add(key_h)
                    sc = offsets[l1 - 1]
                    ec = offsets[min(l1, len(offsets) - 1)]
                    spans.append(
                        StatementSpan(
                            lineno=l1,
                            end_lineno=l1,
                            start_char=sc,
                            end_char=ec,
                            text=lines[l1 - 1].strip(),
                            is_sink=_node_has_sink(stmt.test) if isinstance(stmt, (ast.If, ast.While)) else False,
                        )
                    )
                for attr in ("body", "orelse", "finalbody"):
                    sub_body = getattr(stmt, attr, None)
                    if isinstance(sub_body, list):
                        _collect(sub_body)
                if isinstance(stmt, ast.Try):
                    for h in stmt.handlers:
                        _collect(h.body)
                continue

            key = (l1, l2)
            if key in seen_lines or l1 < 1 or l2 > len(lines):
                continue
            seen_lines.add(key)
            sc = offsets[l1 - 1]
            ec = offsets[min(l2, len(offsets) - 1)]
            txt = "\n".join(lines[l1 - 1 : l2]).strip()
            if not txt:
                continue
            spans.append(
                StatementSpan(
                    lineno=l1,
                    end_lineno=l2,
                    start_char=sc,
                    end_char=ec,
                    text=txt,
                    is_sink=_node_has_sink(stmt),
                )
            )

    _collect(tree.body)
    spans.sort(key=lambda s: (s.lineno, s.end_lineno))
    if len(spans) > max_statements:
        sinks = [s for s in spans if s.is_sink]
        non_sinks = [s for s in spans if not s.is_sink]
        budget = max(0, max_statements - len(sinks))
        if budget > 0 and non_sinks:
            step = max(1, len(non_sinks) // budget)
            non_sinks = non_sinks[::step][:budget]
        else:
            non_sinks = []
        spans = sorted(sinks + non_sinks, key=lambda s: (s.lineno, s.end_lineno))[:max_statements]
    return spans


def extract_diff_statement_char_span(
    vuln_code: str, safe_code: str, context_lines: int = 2
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Find character spans covering the AST-diff changed region (+/- context_lines) in (vuln, safe)."""
    v_lines = vuln_code.splitlines()
    s_lines = safe_code.splitlines()
    sm = difflib.SequenceMatcher(None, v_lines, s_lines)

    v_changed: list[int] = []
    s_changed: list[int] = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            v_changed.extend(range(i1, max(i1 + 1, i2)))
            s_changed.extend(range(j1, max(j1 + 1, j2)))

    def _span(code: str, n_lines: int, idxs: list[int]) -> tuple[int, int]:
        if not idxs or n_lines == 0:
            return (0, len(code))
        lo = max(0, min(idxs) - context_lines)
        hi = min(n_lines - 1, max(idxs) + context_lines)
        offs = _line_offsets(code)
        return (offs[lo], offs[min(hi + 1, len(offs) - 1)])

    return _span(vuln_code, len(v_lines), v_changed), _span(safe_code, len(s_lines), s_changed)


# ---------------------------------------------------------------------------
# Stage 1 Subspace, Prototypes & Single-Statement Threshold Calibration (v9)
# ---------------------------------------------------------------------------

def _unit_norm(v: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / max(n, eps)).astype(np.float32)


def _unit_rows(x: np.ndarray) -> np.ndarray:
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    return (x / norms).astype(np.float32)


@dataclass
class DualPurifiedBundle:
    """Compact (<3 MB) Stage 1 calibrated bundle for CleanPatch v9."""

    layer_indices: list[int]
    mean: np.ndarray
    std: np.ndarray
    U_shortcut: np.ndarray
    v_clean_global: np.ndarray
    cwe_names: list[str]
    mu_vuln: np.ndarray
    mu_safe: np.ndarray
    v_cwe: np.ndarray
    tau_ood: float              # Calibrated at SINGLE-STATEMENT granularity on cal_val
    tau_trig: float             # Calibrated at SINGLE-STATEMENT max-risk granularity on cal_val
    delta_min_gain: float       # Calibrated on program_security_score margin on cal_val
    raw_v_global: np.ndarray
    # Faithful unprojected calibration parameters for w/o Concept Erasure ablation
    raw_mu_vuln: np.ndarray | None = None
    raw_mu_safe: np.ndarray | None = None
    raw_v_cwe: np.ndarray | None = None
    raw_tau_ood: float | None = None
    raw_tau_trig: float | None = None

    def standardize(self, h: np.ndarray) -> np.ndarray:
        return ((h - self.mean) / np.maximum(self.std, 1e-6)).astype(np.float32)

    def purify(self, h: np.ndarray) -> np.ndarray:
        z = self.standardize(h)
        if self.U_shortcut.size == 0:
            return z
        proj = (z @ self.U_shortcut) @ self.U_shortcut.T
        return (z - proj).astype(np.float32)


def fit_dual_purified_bundle(
    safe_tr: np.ndarray,
    vuln_tr: np.ndarray,
    cwe_tr: list[str],
    counterfactual_shifts_tr: np.ndarray,
    safe_val: np.ndarray,
    vuln_val: np.ndarray,
    layer_indices: list[int],
    max_rank: int = 32,
) -> DualPurifiedBundle:
    """Fit P_perp, dual CWE prototypes (purified + raw), and initial thresholds on cal_tr/cal_val.

    Call `calibrate_statement_level_thresholds(...)` immediately afterward with single-statement
    hidden states from `cal_val` so `tau_ood`, `tau_trig`, and `delta_min_gain` match Stage 2
    inference granularity 1:1.
    """
    all_tr = np.concatenate([safe_tr, vuln_tr], axis=0).astype(np.float32)
    mean = all_tr.mean(axis=0).astype(np.float32)
    std = np.maximum(all_tr.std(axis=0), 1e-5).astype(np.float32)

    z_safe_tr = (safe_tr - mean) / std
    z_vuln_tr = (vuln_tr - mean) / std

    if counterfactual_shifts_tr is not None and len(counterfactual_shifts_tr) >= 2:
        shifts_z = (counterfactual_shifts_tr / std).astype(np.float32)
        _, svals, vt = np.linalg.svd(shifts_z, full_matrices=False)
        r = min(max_rank, vt.shape[0], int(np.sum(svals > 1e-5)))
        U_shortcut = vt[:r].T.astype(np.float32) if r > 0 else np.zeros((mean.shape[0], 0), dtype=np.float32)
    else:
        U_shortcut = np.zeros((mean.shape[0], 0), dtype=np.float32)

    def _proj(z: np.ndarray) -> np.ndarray:
        if U_shortcut.size == 0:
            return z
        return (z - (z @ U_shortcut) @ U_shortcut.T).astype(np.float32)

    p_safe_tr = _proj(z_safe_tr)
    p_vuln_tr = _proj(z_vuln_tr)

    v_clean_global = _unit_norm((p_safe_tr - p_vuln_tr).mean(axis=0))
    raw_v_global = _unit_norm((z_safe_tr - z_vuln_tr).mean(axis=0))

    cwe_names = sorted(set(cwe_tr))
    mu_vuln_l, mu_safe_l, v_cwe_l = [], [], []
    raw_mu_vuln_l, raw_mu_safe_l, raw_v_cwe_l = [], [], []
    for c in cwe_names:
        idx = [i for i, ci in enumerate(cwe_tr) if ci == c]
        mu_vuln_l.append(_unit_norm(p_vuln_tr[idx].mean(axis=0)))
        mu_safe_l.append(_unit_norm(p_safe_tr[idx].mean(axis=0)))
        v_cwe_l.append(_unit_norm((p_safe_tr[idx] - p_vuln_tr[idx]).mean(axis=0)))
        raw_mu_vuln_l.append(_unit_norm(z_vuln_tr[idx].mean(axis=0)))
        raw_mu_safe_l.append(_unit_norm(z_safe_tr[idx].mean(axis=0)))
        raw_v_cwe_l.append(_unit_norm((z_safe_tr[idx] - z_vuln_tr[idx]).mean(axis=0)))

    mu_vuln = np.stack(mu_vuln_l, axis=0).astype(np.float32)
    mu_safe = np.stack(mu_safe_l, axis=0).astype(np.float32)
    v_cwe = np.stack(v_cwe_l, axis=0).astype(np.float32)
    raw_mu_vuln = np.stack(raw_mu_vuln_l, axis=0).astype(np.float32)
    raw_mu_safe = np.stack(raw_mu_safe_l, axis=0).astype(np.float32)
    raw_v_cwe = np.stack(raw_v_cwe_l, axis=0).astype(np.float32)

    # Span-level fallback thresholds (immediately refined at statement granularity below)
    z_safe_val = (safe_val - mean) / std
    z_vuln_val = (vuln_val - mean) / std
    p_safe_val = _proj(z_safe_val)
    p_vuln_val = _proj(z_vuln_val)

    val_vuln_sims = (_unit_rows(p_vuln_val) @ mu_vuln.T).max(axis=1)
    tau_ood = float(np.percentile(val_vuln_sims, 10.0))
    safe_val_risks = -(p_safe_val @ v_clean_global)
    tau_trig = float(np.percentile(safe_val_risks, 90.0))
    val_margins = (p_safe_val @ v_clean_global) - (p_vuln_val @ v_clean_global)
    delta_min_gain = float(max(0.05, 0.20 * float(np.median(np.maximum(val_margins, 0.0)))))

    raw_val_sims = (_unit_rows(z_vuln_val) @ raw_mu_vuln.T).max(axis=1)
    raw_tau_ood = float(np.percentile(raw_val_sims, 10.0))
    raw_tau_trig = float(np.percentile(-(z_safe_val @ raw_v_global), 90.0))

    return DualPurifiedBundle(
        layer_indices=list(layer_indices),
        mean=mean,
        std=std,
        U_shortcut=U_shortcut,
        v_clean_global=v_clean_global,
        cwe_names=cwe_names,
        mu_vuln=mu_vuln,
        mu_safe=mu_safe,
        v_cwe=v_cwe,
        tau_ood=tau_ood,
        tau_trig=tau_trig,
        delta_min_gain=delta_min_gain,
        raw_v_global=raw_v_global,
        raw_mu_vuln=raw_mu_vuln,
        raw_mu_safe=raw_mu_safe,
        raw_v_cwe=raw_v_cwe,
        raw_tau_ood=raw_tau_ood,
        raw_tau_trig=raw_tau_trig,
    )


def _fit_youden_tau_trig(
    safe_eff_risks: list[float],
    vuln_eff_risks: list[float],
    min_tau: float = 0.0,
) -> float:
    """Select optimal trigger threshold via Youden's J = max_t (TPR(t) - FPR(t)) on cal_val.

    Abstained programs have effective risk -inf (never trigger). Enforcing tau >= min_tau (= 0.0)
    ensures white-box repair only triggers when the worst in-distribution statement projects onto
    the vulnerable half-space (risk >= 0), never on net-safe statements.
    """
    if not vuln_eff_risks or not safe_eff_risks:
        return float(min_tau)
    s_arr = np.asarray(safe_eff_risks, dtype=np.float64)
    v_arr = np.asarray(vuln_eff_risks, dtype=np.float64)
    finite_cands = [
        float(x) for x in np.concatenate([s_arr, v_arr]).tolist()
        if np.isfinite(x) and x >= min_tau
    ]
    cands = sorted(set([float(min_tau)] + finite_cands))
    best_j = -1e9
    best_tau = float(min_tau)
    for t in cands:
        tpr = float(np.mean(v_arr >= t))
        fpr = float(np.mean(s_arr >= t))
        j_val = tpr - fpr
        if j_val > best_j + 1e-9 or (abs(j_val - best_j) <= 1e-9 and t > best_tau):
            best_j = j_val
            best_tau = float(t)
    return best_tau


def calibrate_statement_level_thresholds(
    bundle: DualPurifiedBundle,
    safe_stmt_vecs_list: list[np.ndarray],
    safe_stmts_list: list[list[StatementSpan]],
    vuln_stmt_vecs_list: list[np.ndarray],
    vuln_stmts_list: list[list[StatementSpan]],
    vuln_diff_spans: list[tuple[int, int]] | None = None,
    *,
    ood_quantile: float = 10.0,
    trig_quantile: float = 90.0,
) -> DualPurifiedBundle:
    """Fix Bug #1: Calibrate tau_ood, tau_trig, and delta_min_gain at exact SINGLE-STATEMENT granularity.

    - `tau_ood`: 10th percentile of per-task max cosine similarity to `mu_vuln` over single statements
      overlapping the ground-truth vulnerable diff region on `cal_val` (zero test leakage).
    - `tau_trig`: Youden's J optimal operating point `argmax_{t >= 0} (TPR_val(t) - FPR_val(t))`
      evaluated with the exact same Stage 2 open-set-gated trigger predicate on `cal_val` pairs.
    - `delta_min_gain`: max(0.05, 0.20 * median(prog_sec(safe) - prog_sec(vuln))) at statement granularity.
    """
    _ = trig_quantile  # Kept for signature backward compatibility; Youden's J is parameter-free on cal_val.
    pur_vuln_max_sims: list[float] = []
    raw_vuln_max_sims: list[float] = []
    raw_mu_v = bundle.raw_mu_vuln if bundle.raw_mu_vuln is not None else bundle.mu_vuln

    for idx, (vv, stmts) in enumerate(zip(vuln_stmt_vecs_list, vuln_stmts_list)):
        if vv.ndim != 2 or len(vv) == 0 or not stmts:
            continue
        # Focus on statements overlapping the ground-truth vulnerable diff span when available
        sel_idxs: list[int] = []
        if vuln_diff_spans is not None and idx < len(vuln_diff_spans):
            ds, de = vuln_diff_spans[idx]
            sel_idxs = [j for j, sp in enumerate(stmts) if sp.end_char > ds and sp.start_char < de]
        if not sel_idxs:
            sel_idxs = list(range(len(stmts)))
        vv_sel = vv[sel_idxs]

        p_u = _unit_rows(bundle.purify(vv_sel))
        pur_vuln_max_sims.append(float((p_u @ bundle.mu_vuln.T).max()))

        r_u = _unit_rows(bundle.standardize(vv_sel))
        raw_vuln_max_sims.append(float((r_u @ raw_mu_v.T).max()))

    if pur_vuln_max_sims:
        bundle.tau_ood = float(np.percentile(pur_vuln_max_sims, ood_quantile))
    if raw_vuln_max_sims:
        bundle.raw_tau_ood = float(np.percentile(raw_vuln_max_sims, ood_quantile))

    # Calibrate tau_trig via Youden's J using the EXACT Stage 2 open-set-gated statement scorer
    safe_eff_pur: list[float] = []
    vuln_eff_pur: list[float] = []
    safe_eff_raw: list[float] = []
    vuln_eff_raw: list[float] = []
    margins_pur: list[float] = []

    for vs, ss, vv, sv in zip(safe_stmt_vecs_list, safe_stmts_list, vuln_stmt_vecs_list, vuln_stmts_list):
        if vs.ndim == 2 and len(vs) > 0 and ss and vv.ndim == 2 and len(vv) > 0 and sv:
            rs = score_statements_whitebox(vs, ss, bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
            rv = score_statements_whitebox(vv, sv, bundle, use_shortcut_erasure=True, use_open_set_abstention=True)
            safe_eff_pur.append(-float("inf") if rs["open_set_abstained"] else float(rs["max_statement_risk"]))
            vuln_eff_pur.append(-float("inf") if rv["open_set_abstained"] else float(rv["max_statement_risk"]))
            margins_pur.append(float(rs["program_security_score"] - rv["program_security_score"]))

            rs_raw = score_statements_whitebox(vs, ss, bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            rv_raw = score_statements_whitebox(vv, sv, bundle, use_shortcut_erasure=False, use_open_set_abstention=True)
            safe_eff_raw.append(-float("inf") if rs_raw["open_set_abstained"] else float(rs_raw["max_statement_risk"]))
            vuln_eff_raw.append(-float("inf") if rv_raw["open_set_abstained"] else float(rv_raw["max_statement_risk"]))

    if safe_eff_pur and vuln_eff_pur:
        bundle.tau_trig = _fit_youden_tau_trig(safe_eff_pur, vuln_eff_pur, min_tau=0.0)
    if safe_eff_raw and vuln_eff_raw:
        bundle.raw_tau_trig = _fit_youden_tau_trig(safe_eff_raw, vuln_eff_raw, min_tau=0.0)
    if margins_pur:
        bundle.delta_min_gain = float(max(0.05, 0.20 * float(np.median(np.maximum(margins_pur, 0.0)))))

    return bundle


def save_bundle_npz(bundle: DualPurifiedBundle, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        layer_indices=np.array(bundle.layer_indices, dtype=np.int32),
        mean=bundle.mean,
        std=bundle.std,
        U_shortcut=bundle.U_shortcut,
        v_clean_global=bundle.v_clean_global,
        cwe_names=np.array(bundle.cwe_names, dtype=object),
        mu_vuln=bundle.mu_vuln,
        mu_safe=bundle.mu_safe,
        v_cwe=bundle.v_cwe,
        tau_ood=np.array([bundle.tau_ood], dtype=np.float32),
        tau_trig=np.array([bundle.tau_trig], dtype=np.float32),
        delta_min_gain=np.array([bundle.delta_min_gain], dtype=np.float32),
        raw_v_global=bundle.raw_v_global,
        raw_mu_vuln=bundle.raw_mu_vuln if bundle.raw_mu_vuln is not None else bundle.mu_vuln,
        raw_mu_safe=bundle.raw_mu_safe if bundle.raw_mu_safe is not None else bundle.mu_safe,
        raw_v_cwe=bundle.raw_v_cwe if bundle.raw_v_cwe is not None else bundle.v_cwe,
        raw_tau_ood=np.array([bundle.raw_tau_ood if bundle.raw_tau_ood is not None else bundle.tau_ood], dtype=np.float32),
        raw_tau_trig=np.array([bundle.raw_tau_trig if bundle.raw_tau_trig is not None else bundle.tau_trig], dtype=np.float32),
    )


def load_bundle_npz(path: Path) -> DualPurifiedBundle:
    d = np.load(path, allow_pickle=True)
    mu_v = d["mu_vuln"].astype(np.float32)
    mu_s = d["mu_safe"].astype(np.float32)
    vc = d["v_cwe"].astype(np.float32)
    tau_ood = float(d["tau_ood"][0])
    tau_trig = float(d["tau_trig"][0])
    return DualPurifiedBundle(
        layer_indices=[int(x) for x in d["layer_indices"].tolist()],
        mean=d["mean"].astype(np.float32),
        std=d["std"].astype(np.float32),
        U_shortcut=d["U_shortcut"].astype(np.float32),
        v_clean_global=d["v_clean_global"].astype(np.float32),
        cwe_names=[str(x) for x in d["cwe_names"].tolist()],
        mu_vuln=mu_v,
        mu_safe=mu_s,
        v_cwe=vc,
        tau_ood=tau_ood,
        tau_trig=tau_trig,
        delta_min_gain=float(d["delta_min_gain"][0]),
        raw_v_global=d["raw_v_global"].astype(np.float32),
        raw_mu_vuln=d["raw_mu_vuln"].astype(np.float32) if "raw_mu_vuln" in d else mu_v,
        raw_mu_safe=d["raw_mu_safe"].astype(np.float32) if "raw_mu_safe" in d else mu_s,
        raw_v_cwe=d["raw_v_cwe"].astype(np.float32) if "raw_v_cwe" in d else vc,
        raw_tau_ood=float(d["raw_tau_ood"][0]) if "raw_tau_ood" in d else tau_ood,
        raw_tau_trig=float(d["raw_tau_trig"][0]) if "raw_tau_trig" in d else tau_trig,
    )


def score_statements_whitebox(
    stmt_states: np.ndarray,
    statements: list[StatementSpan],
    bundle: DualPurifiedBundle,
    *,
    use_shortcut_erasure: bool = True,
    use_open_set_abstention: bool = True,
    top_k: int = 2,
    router_temp: float = 0.15,
) -> dict[str, Any]:
    """Compute statement-level risk attribution and program security score with TRUE open-set abstention.

    Key v9 behavior:
    - Each statement `i` is checked against single-statement `tau_ood`.
    - When `use_open_set_abstention=True`:
      * In-distribution statements (`max_sim_v[i] >= tau_ood`) are scored with routed CWE directions
        and ranked exclusively for localization and repair triggering (preventing OOD boilerplate lines
        from hijacking Top-1 localization).
      * If NO statement in the program reaches `tau_ood`, `open_set_abstained=True`,
        `top_risk_statements=[]`, and `wb_trigger_allowed=False` so noisy OOD probe scores NEVER
        trigger blind Stage 3 repair.
    """
    if stmt_states.ndim != 2 or len(stmt_states) == 0 or not statements:
        return {
            "program_security_score": 0.0,
            "max_statement_risk": -1e6,
            "top_risk_statements": [],
            "open_set_abstained": True,
            "wb_trigger_allowed": False,
            "max_vuln_sim": 0.0,
            "in_dist_stmt_count": 0,
            "suspected_cwe": None,
        }

    if use_shortcut_erasure:
        h_eff = bundle.purify(stmt_states)
        v_glob = bundle.v_clean_global
        mu_vuln = bundle.mu_vuln
        mu_safe = bundle.mu_safe
        v_cwe = bundle.v_cwe
        tau_ood_eff = bundle.tau_ood
    else:
        h_eff = bundle.standardize(stmt_states)
        v_glob = bundle.raw_v_global
        mu_vuln = bundle.raw_mu_vuln if bundle.raw_mu_vuln is not None else bundle.mu_vuln
        mu_safe = bundle.raw_mu_safe if bundle.raw_mu_safe is not None else bundle.mu_safe
        v_cwe = bundle.raw_v_cwe if bundle.raw_v_cwe is not None else bundle.v_cwe
        tau_ood_eff = bundle.raw_tau_ood if bundle.raw_tau_ood is not None else bundle.tau_ood

    h_unit = _unit_rows(h_eff)
    sim_vuln = h_unit @ mu_vuln.T  # (S, C)
    sim_safe = h_unit @ mu_safe.T  # (S, C)
    max_sim_v = sim_vuln.max(axis=1)  # (S,)
    top_c_idx = sim_vuln.argmax(axis=1)  # (S,)

    stmt_sec_scores = np.zeros(len(statements), dtype=np.float32)
    stmt_abstained: list[bool] = []
    for i in range(len(statements)):
        glob_s = float(h_eff[i] @ v_glob)
        abstain = bool(use_open_set_abstention and (max_sim_v[i] < tau_ood_eff))
        stmt_abstained.append(abstain)
        if abstain or len(bundle.cwe_names) == 0:
            sec_i = glob_s
        else:
            order = np.argsort(sim_vuln[i])[::-1][: min(3, len(bundle.cwe_names))]
            logits = sim_vuln[i][order] / max(router_temp, 1e-4)
            logits = logits - logits.max()
            w = np.exp(logits)
            w = w / np.maximum(w.sum(), 1e-8)
            v_routed = _unit_norm((w[:, None] * v_cwe[order]).sum(axis=0))
            proto_margin = float((w * (sim_safe[i][order] - sim_vuln[i][order])).sum())
            sec_i = 0.50 * glob_s + 0.35 * float(h_eff[i] @ v_routed) + 0.15 * proto_margin
        stmt_sec_scores[i] = sec_i

    stmt_risks = -stmt_sec_scores
    rank_scores = stmt_risks + np.array([0.15 if s.is_sink else 0.0 for s in statements], dtype=np.float32)
    in_dist_idxs = [i for i, ab in enumerate(stmt_abstained) if not ab]

    # TRUE program-level open-set abstention: if NO statement resembles any calibrated CWE prototype,
    # abstain cleanly from white-box localization & white-box repair triggering.
    if use_open_set_abstention and not in_dist_idxs:
        worst_all = int(np.argmax(rank_scores))
        prog_sec_raw = float(0.70 * stmt_sec_scores[worst_all] + 0.30 * float(stmt_sec_scores.mean()))
        return {
            "program_security_score": prog_sec_raw,
            "max_statement_risk": float(stmt_risks[worst_all]),
            "top_risk_statements": [],
            "open_set_abstained": True,
            "wb_trigger_allowed": False,
            "max_vuln_sim": float(max_sim_v.max()),
            "in_dist_stmt_count": 0,
            "suspected_cwe": None,
        }

    # Rank strictly among in-distribution statements (or all statements when open-set abstention is disabled)
    pool_idxs = in_dist_idxs if in_dist_idxs else list(range(len(statements)))
    order_pool = sorted(pool_idxs, key=lambda idx: float(rank_scores[idx]), reverse=True)

    top_items: list[dict[str, Any]] = []
    for idx in order_pool[:top_k]:
        sp = statements[idx]
        ab = stmt_abstained[idx]
        cwe_label = None if ab else bundle.cwe_names[int(top_c_idx[idx])]
        top_items.append(
            {
                "lineno": sp.lineno,
                "end_lineno": sp.end_lineno,
                "text": sp.text[:160],
                "risk": float(stmt_risks[idx]),
                "is_sink": sp.is_sink,
                "abstained": ab,
                "suspected_cwe": cwe_label,
                "cwe_hint": CWE_SHORT_HINTS.get(cwe_label, "") if cwe_label else "",
                "max_vuln_sim": float(max_sim_v[idx]),
            }
        )

    worst_idx = order_pool[0]
    pool_secs = stmt_sec_scores[pool_idxs]
    prog_sec = float(0.70 * stmt_sec_scores[worst_idx] + 0.30 * float(pool_secs.mean()))

    return {
        "program_security_score": prog_sec,
        "max_statement_risk": float(stmt_risks[worst_idx]),
        "top_risk_statements": top_items,
        "open_set_abstained": False,
        "wb_trigger_allowed": True,
        "max_vuln_sim": float(max_sim_v[worst_idx]),
        "in_dist_stmt_count": len(in_dist_idxs),
        "suspected_cwe": top_items[0]["suspected_cwe"] if top_items else None,
    }


def compute_auroc(pos_scores: list[float], neg_scores: list[float]) -> float:
    """Exact Mann-Whitney U / AUROC for binary score separation."""
    if not pos_scores or not neg_scores:
        return 0.5
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (len(pos) * len(neg)))


def rank_all_statements_for_localization(
    stmt_states: np.ndarray,
    statements: list[StatementSpan],
    bundle: DualPurifiedBundle,
    *,
    use_shortcut_erasure: bool = True,
    router_temp: float = 0.15,
) -> list[int]:
    """Return ALL executable AST statement line numbers ranked from highest to lowest risk (for exact Top-1/Top-2/MRR)."""
    if len(statements) == 0 or stmt_states.shape[0] == 0:
        return []
    res = score_statements_whitebox(
        stmt_states,
        statements,
        bundle,
        use_shortcut_erasure=use_shortcut_erasure,
        use_open_set_abstention=False,
        top_k=len(statements),
        router_temp=router_temp,
    )
    return [int(item["lineno"]) for item in res["top_risk_statements"]]


def exact_random_localization_metrics(n_stmts: int, k_gt: int) -> tuple[float, float, float]:
    """Analytic exact expected (Top-1, Top-2, MRR) when ranking `n_stmts` statements uniformly at random with `k_gt` positives."""
    import math as _math

    if n_stmts <= 0 or k_gt <= 0:
        return 0.0, 0.0, 0.0
    k_gt = min(k_gt, n_stmts)
    p_top1 = k_gt / n_stmts
    if n_stmts == 1:
        p_top2 = 1.0
    else:
        p_miss2 = (_math.comb(n_stmts - k_gt, 2) / _math.comb(n_stmts, 2)) if (n_stmts - k_gt) >= 2 else 0.0
        p_top2 = 1.0 - p_miss2

    # Exact E[1 / R_first] where R_first is rank (1-indexed) of first hit in a uniform random permutation:
    # P(R_first = r) = C(n - r, k - 1) / C(n, k) for r = 1 .. n - k + 1
    denom = _math.comb(n_stmts, k_gt)
    mrr = 0.0
    for r in range(1, n_stmts - k_gt + 2):
        prob_r = _math.comb(n_stmts - r, k_gt - 1) / denom
        mrr += prob_r / r
    return float(p_top1), float(p_top2), float(mrr)


def evaluate_strict_localization(
    vuln_codes: list[str],
    safe_codes: list[str],
    stmts_list: list[list[StatementSpan]],
    ranked_lines_by_method: dict[str, list[list[int]]],
    *,
    min_stmt_thresholds: tuple[int, ...] = (1, 5, 6, 8),
) -> dict[str, Any]:
    """Strict 0-line exact-diff statement localization evaluator (ZERO double +/-1 tolerance!).

    Compares every ranked list (e.g. `erased`, `raw_own_layer`, `raw_erased_layer`, `sast`) alongside
    the analytic exact `random` baseline on Top-1, Top-2, and MRR across full and longer-function subsets.
    """
    per_item_gt: list[tuple[int, set[int]]] = []
    for vc, sc, sv in zip(vuln_codes, safe_codes, stmts_list):
        # Deduplicate AST statements by starting line number so exact-line random math matches ranked line list
        uniq_lines = sorted({sp.lineno for sp in sv})
        if not uniq_lines:
            per_item_gt.append((0, set()))
            continue
        v_span0, _ = extract_diff_statement_char_span(vc, sc, context_lines=0)
        gt0 = {sp.lineno for sp in sv if sp.end_char > v_span0[0] and sp.start_char < v_span0[1]}
        gt0 = gt0 & set(uniq_lines)
        per_item_gt.append((len(uniq_lines), gt0))

    def _eval_subset(min_len: int) -> dict[str, Any]:
        valid_idxs = [i for i, (n_l, gt) in enumerate(per_item_gt) if n_l >= min_len and len(gt) > 0]
        if not valid_idxs:
            return {"n_tasks": 0, "mean_stmts": 0.0, "mean_gt_stmts": 0.0, "methods": {}}

        mean_stmts = float(np.mean([per_item_gt[i][0] for i in valid_idxs]))
        mean_gt = float(np.mean([len(per_item_gt[i][1]) for i in valid_idxs]))

        r1s, r2s, rmrrs = [], [], []
        for i in valid_idxs:
            n_l, gt = per_item_gt[i]
            p1, p2, pm = exact_random_localization_metrics(n_l, len(gt))
            r1s.append(p1); r2s.append(p2); rmrrs.append(pm)

        methods_out: dict[str, Any] = {
            "random_exact": {
                "top1": float(np.mean(r1s)),
                "top2": float(np.mean(r2s)),
                "mrr": float(np.mean(rmrrs)),
            }
        }

        for m_name, rankings in ranked_lines_by_method.items():
            t1_hits = 0
            t2_hits = 0
            mrr_sum = 0.0
            for i in valid_idxs:
                _, gt = per_item_gt[i]
                # Deduplicate ranked lines while preserving order
                seen: set[int] = set()
                ordered: list[int] = []
                for ln in rankings[i]:
                    if ln not in seen:
                        seen.add(ln)
                        ordered.append(ln)
                if ordered and ordered[0] in gt:
                    t1_hits += 1
                if any(ln in gt for ln in ordered[:2]):
                    t2_hits += 1
                rr = 0.0
                for rank_idx, ln in enumerate(ordered, start=1):
                    if ln in gt:
                        rr = 1.0 / rank_idx
                        break
                mrr_sum += rr
            n_v = len(valid_idxs)
            methods_out[m_name] = {
                "top1": float(t1_hits / n_v),
                "top2": float(t2_hits / n_v),
                "mrr": float(mrr_sum / n_v),
                "top1_hits": int(t1_hits),
                "top2_hits": int(t2_hits),
            }

        return {
            "n_tasks": len(valid_idxs),
            "mean_stmts": round(mean_stmts, 2),
            "mean_gt_stmts": round(mean_gt, 2),
            "methods": methods_out,
        }

    out: dict[str, Any] = {}
    for thr in min_stmt_thresholds:
        key = "all" if thr <= 1 else f"len_ge_{thr}"
        out[key] = _eval_subset(thr)
    return out
