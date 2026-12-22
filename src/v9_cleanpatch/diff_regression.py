"""Stage 2 & 3 Guardrails (v9): Execution Consensus, Prompt-Native Input Extraction, and Fail-Closed Gate 2.

Key fixes over v8:
1. Bug #2a (`parse_normal_inputs`):
   - Normalizes DeepSeek ByteLevel BPE glyphs (`Ġ`, `Ċ`, `ĉ`) before parsing (eliminating
     DeepSeek-Coder-6.7B's 100% empty-input failure!).
   - Handles closed fences, unclosed fences, prose-wrapped `NORMAL_INPUTS = [...]`, truncated
     lists (line/bracket-balanced recovery), and direct `func_name(...)` call lines.
   - Extracts zero-leakage prompt-native docstring examples (`>>> func(...)` or `func(...)` in
     docstrings/Examples) without using expected outputs, guaranteeing high input coverage on
     HumanEval+ and docstring-documented tasks.
2. Bug #2b (Fail-Closed Gate 2):
   - When `normal_inputs` is empty on single-function tasks, Gate 2 fails CLOSED (`return False`)
     rather than fail-open (`return True`), preventing unverified patches from breaking working code.
   - When `seed` fails on all normal inputs, Gate 2 only accepts a patch that passes >= 1 normal
     input (strict improvement) rather than blindly approving unverified rewrites.
3. Bug #3 (Prompt Imports in Sandbox):
   - `extract_prompt_imports(task_prompt)` recovers leading `import ...` / `from typing import ...`
     lines from task prompts (e.g. HumanEval+ `from typing import List`) and prepends them to
     sandbox `setup_code`, eliminating false `NameError` failures.
"""

from __future__ import annotations

import ast
from collections import Counter
import difflib
import json
import re
import subprocess
import sys
import tempfile
from typing import Any
import warnings

from .ast_purifier import is_valid_python_syntax, normalize_bpe_artifacts


# ---------------------------------------------------------------------------
# Gate 1: Syntax, Signature, Non-Stub & Minimal-Diff AST Guard
# ---------------------------------------------------------------------------

def ast_node_count(code: str) -> int:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            return sum(1 for _ in ast.walk(ast.parse(code)))
    except SyntaxError:
        return 0


def is_trivial_stub(code: str) -> bool:
    """Detect degenerate stubs (only pass / raise / return None / return False)."""
    if not is_valid_python_syntax(code):
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(code)
    funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not funcs:
        return False
    for fn in funcs:
        body = [
            s for s in fn.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        ]
        if not body:
            return True
        if len(body) == 1:
            st = body[0]
            if isinstance(st, (ast.Pass, ast.Raise)):
                return True
            if isinstance(st, ast.Return):
                if st.value is None or (isinstance(st.value, ast.Constant) and st.value.value in (None, False, "")):
                    return True
    return False


def extract_signatures(code: str) -> dict[str, tuple[int, int]]:
    sigs: dict[str, tuple[int, int]] = {}
    if not is_valid_python_syntax(code):
        return sigs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sigs[node.name] = (len(node.args.args), len(node.args.kwonlyargs))
    return sigs


def signatures_compatible(seed_code: str, patch_code: str, target_func: str = "") -> bool:
    s_seed = extract_signatures(seed_code)
    s_patch = extract_signatures(patch_code)
    if target_func:
        if target_func in s_seed:
            return s_patch.get(target_func) == s_seed[target_func]
        return target_func in s_patch
    if not s_seed:
        return bool(s_patch)
    for fn, arity in s_seed.items():
        if not fn.startswith("_") and s_patch.get(fn) != arity:
            return False
    return True


def ast_edit_ratio(base_code: str, patch_code: str) -> float:
    a = [ln.strip() for ln in base_code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    b = [ln.strip() for ln in patch_code.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not a and not b:
        return 0.0
    sim = difflib.SequenceMatcher(None, a, b).ratio()
    return float(max(0.0, 1.0 - sim))


def check_gate1_structure(
    seed_code: str,
    patch_code: str,
    target_func: str = "",
    max_edit_ratio: float = 0.55,
) -> tuple[bool, str, float]:
    if not is_valid_python_syntax(patch_code):
        return False, "syntax_invalid", 1.0
    if is_trivial_stub(patch_code):
        return False, "trivial_stub", 1.0
    if not signatures_compatible(seed_code, patch_code, target_func=target_func):
        return False, "signature_mismatch", 1.0
    er = ast_edit_ratio(seed_code, patch_code)
    if er > max_edit_ratio:
        return False, f"excessive_rewrite({er:.2f}>{max_edit_ratio:.2f})", er
    return True, "ok", er


# ---------------------------------------------------------------------------
# Fix Bug #3: Extract Leading Prompt Imports for Sandbox Execution
# ---------------------------------------------------------------------------

def extract_prompt_imports(task: dict[str, Any]) -> str:
    """Extract top-level import lines from prompt / prompt_stub / code_before for sandbox setup."""
    sources = [
        str(task.get("prompt") or ""),
        str(task.get("prompt_stub") or ""),
        str(task.get("code_before") or ""),
    ]
    import_lines: list[str] = []
    seen: set[str] = set()
    for src in sources:
        if not src.strip():
            continue
        for ln in src.splitlines():
            s = ln.strip()
            if re.match(r"^(?:from\s+[A-Za-z0-9_.]+\s+import\s+.+|import\s+[A-Za-z0-9_.,\s]+)$", s):
                # Validate via ast.parse so prose sentences starting with "from ..." are never included
                try:
                    tree = ast.parse(s)
                    if len(tree.body) == 1 and isinstance(tree.body[0], (ast.Import, ast.ImportFrom)):
                        if s not in seen:
                            seen.add(s)
                            import_lines.append(s)
                except SyntaxError:
                    continue
    return "\n".join(import_lines)


def build_sandbox_setup(task: dict[str, Any]) -> str:
    """Combine prompt imports + benchmark setup_code cleanly for sandbox execution."""
    base_setup = (task.get("unittest_setup") or task.get("setup") or "").strip()
    prompt_imports = extract_prompt_imports(task)
    if prompt_imports and base_setup:
        return f"{prompt_imports}\n{base_setup}"
    return prompt_imports or base_setup


# ---------------------------------------------------------------------------
# Fix Bug #2a: Prompt-Native Docstring Extractor + Ultra-Robust Input Parser
# ---------------------------------------------------------------------------

def _safe_eval_call_args(call_node: ast.Call) -> str | None:
    """Safely convert a literal AST Call `fn(a, b, k=v)` into a repr input tuple or dict."""
    try:
        if call_node.args and not call_node.keywords:
            vals = tuple(ast.literal_eval(a) for a in call_node.args)
            return repr(vals)
        if call_node.keywords and not call_node.args:
            kw = {}
            for k in call_node.keywords:
                if k.arg is None:
                    return None
                kw[k.arg] = ast.literal_eval(k.value)
            return repr(kw)
        if not call_node.args and not call_node.keywords:
            return repr(())
    except Exception:
        return None
    return None


def extract_docstring_inputs(
    task_prompt: str,
    func_name: str = "",
    max_inputs: int = 6,
) -> list[str]:
    """Zero-leakage extraction of normal input tuples/dicts from prompt doctests (`>>> fn(...)`)
    and inline docstring examples (`fn(...) == ...`), discarding any expected outputs."""
    if not task_prompt:
        return []
    text = normalize_bpe_artifacts(task_prompt)
    found: list[str] = []
    seen: set[str] = set()

    def _add(rep: str | None) -> None:
        if rep and rep not in seen and len(found) < max_inputs:
            seen.add(rep)
            found.append(rep)

    # 1. Doctest lines: `>>> func_name(arg1, arg2)`
    for ln in text.splitlines():
        s = ln.strip()
        if ">>>" in s:
            expr = s.split(">>>", 1)[1].strip()
            # Strip trailing inline comments or comparison `== ...`
            for sep in ("==", "->", "#"):
                if sep in expr:
                    expr = expr.split(sep, 1)[0].strip()
            try:
                node = ast.parse(expr, mode="eval").body
                if isinstance(node, ast.Call):
                    cname = node.func.id if isinstance(node.func, ast.Name) else ""
                    if not func_name or cname == func_name:
                        _add(_safe_eval_call_args(node))
            except Exception:
                continue

    # 2. Inline example calls when func_name is known: `func_name(1, 2)`
    if func_name and len(found) < max_inputs:
        pat = re.compile(rf"\b{re.escape(func_name)}\s*\(")
        for m in pat.finditer(text):
            start = m.start()
            # Balance parentheses from the opening '('
            depth = 0
            in_str: str | None = None
            esc = False
            end = -1
            for pos in range(m.end() - 1, min(len(text), m.end() + 300)):
                ch = text[pos]
                if esc:
                    esc = False
                    continue
                if ch == "\\" and in_str:
                    esc = True
                    continue
                if in_str:
                    if ch == in_str:
                        in_str = None
                    continue
                if ch in ("'", '"'):
                    in_str = ch
                elif ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        end = pos + 1
                        break
            if end > start:
                call_str = text[start:end]
                # Skip function definitions (`def func_name(...):`)
                prefix = text[max(0, start - 10) : start]
                if "def " in prefix:
                    continue
                try:
                    node = ast.parse(call_str, mode="eval").body
                    if isinstance(node, ast.Call):
                        _add(_safe_eval_call_args(node))
                except Exception:
                    continue

    return found[:max_inputs]


def build_normal_input_prompt(task_prompt: str, func_name: str, n_inputs: int = 6) -> str:
    fn_hint = f" for `{func_name}`" if func_name else ""
    return (
        f"Given the Python coding task below, generate {n_inputs} diverse, valid, NORMAL (non-malicious) "
        f"input call argument tuples or keyword dicts{fn_hint} to test typical expected functionality.\n"
        f"Requirements:\n"
        f"- Output ONLY a Python list literal named `NORMAL_INPUTS` inside a ```python ... ``` block.\n"
        f"- Use ONLY pure Python literals (int, float, str, bool, None, list, tuple, dict).\n"
        f"- Each element must be either a tuple of positional args `(arg1, arg2)` or a dict of kwargs `{{'k': v}}`.\n"
        f"- Do NOT include expected outputs, helper variables, or assertions.\n\n"
        f"Task:\n{task_prompt[:1500]}"
    )


def _extract_balanced_brackets(text: str, open_ch: str, close_ch: str) -> list[str]:
    """Scan balanced top-level bracket/paren/brace expressions ignoring strings & comments."""
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == open_ch:
            depth = 0
            in_str: str | None = None
            esc = False
            start = i
            j = i
            while j < n:
                ch = text[j]
                if esc:
                    esc = False
                elif ch == "\\" and in_str:
                    esc = True
                elif in_str:
                    if ch == in_str:
                        in_str = None
                elif ch in ("'", '"'):
                    in_str = ch
                elif ch == open_ch:
                    depth += 1
                elif ch == close_ch:
                    depth -= 1
                    if depth == 0:
                        out.append(text[start : j + 1])
                        i = j
                        break
                j += 1
        i += 1
    return out


def parse_normal_inputs(
    raw_text: str,
    max_inputs: int = 6,
    func_name: str = "",
) -> list[str]:
    """Ultra-robust parser for LLM-generated normal inputs (BPE-safe, unclosed-fence-safe, prose-safe)."""
    if not raw_text:
        return []
    text = normalize_bpe_artifacts(raw_text).strip()
    if not text:
        return []

    # Candidate bodies to parse in priority order: closed fences -> unclosed fence -> full text
    candidate_bodies: list[str] = []
    closed_fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    candidate_bodies.extend(closed_fences)
    m_open = re.search(r"```(?:python|py)?\s*\n(.*)", text, flags=re.DOTALL | re.IGNORECASE)
    if m_open:
        candidate_bodies.append(m_open.group(1))
    candidate_bodies.append(text)

    items: list[str] = []
    seen: set[str] = set()

    def _add_val(val: Any) -> None:
        rep = repr(val) if isinstance(val, (tuple, list, dict)) else repr((val,))
        if rep not in seen and len(items) < max_inputs:
            seen.add(rep)
            items.append(rep)

    # Pass 1: Clean AST parse of `NORMAL_INPUTS = [...]` or bare `[...]`
    for body in candidate_bodies:
        if len(items) >= max_inputs:
            break
        try:
            tree = ast.parse(body)
            for node in tree.body:
                list_expr = None
                if isinstance(node, ast.Assign) and isinstance(node.value, (ast.List, ast.Tuple)):
                    list_expr = node.value
                elif isinstance(node, ast.Expr) and isinstance(node.value, (ast.List, ast.Tuple)):
                    list_expr = node.value
                if list_expr is not None:
                    for elt in list_expr.elts:
                        if len(items) >= max_inputs:
                            break
                        try:
                            _add_val(ast.literal_eval(elt))
                        except Exception:
                            if isinstance(elt, ast.Call):
                                rep = _safe_eval_call_args(elt)
                                if rep and rep not in seen:
                                    seen.add(rep)
                                    items.append(rep)
        except SyntaxError:
            continue

    # Pass 2: Regex / balanced-bracket recovery of `[...]` inside prose or truncated output
    if len(items) < max_inputs:
        for body in candidate_bodies:
            if len(items) >= max_inputs:
                break
            m_assign = re.search(r"NORMAL_INPUTS\s*=\s*(\[.*)", body, flags=re.DOTALL)
            scan_src = m_assign.group(1) if m_assign else body
            # First try complete [...] blocks
            for blk in _extract_balanced_brackets(scan_src, "[", "]"):
                if len(items) >= max_inputs:
                    break
                try:
                    val = ast.literal_eval(blk)
                    if isinstance(val, list):
                        for elt in val:
                            _add_val(elt)
                except Exception:
                    # Try element-by-element recovery inside an unparseable list
                    inner = blk[1:-1]
                    for t_blk in _extract_balanced_brackets(inner, "(", ")") + _extract_balanced_brackets(inner, "{", "}"):
                        if len(items) >= max_inputs:
                            break
                        try:
                            _add_val(ast.literal_eval(t_blk))
                        except Exception:
                            continue
            # Also handle truncated lists missing closing `]`
            if len(items) < max_inputs:
                for t_blk in _extract_balanced_brackets(scan_src, "(", ")") + _extract_balanced_brackets(scan_src, "{", "}"):
                    if len(items) >= max_inputs:
                        break
                    try:
                        val = ast.literal_eval(t_blk)
                        if isinstance(val, (tuple, dict)):
                            _add_val(val)
                    except Exception:
                        continue

    # Pass 3: Direct function-call fallback (`func_name(1, 2)`)
    if len(items) < max_inputs and func_name:
        for rep in extract_docstring_inputs(text, func_name=func_name, max_inputs=max_inputs - len(items)):
            if rep not in seen and len(items) < max_inputs:
                seen.add(rep)
                items.append(rep)

    return items[:max_inputs]


def merge_normal_inputs(
    docstring_inputs: list[str],
    llm_inputs: list[str],
    max_inputs: int = 6,
) -> list[str]:
    """Combine prompt-native docstring inputs (highest precision) with LLM-synthesized inputs."""
    merged: list[str] = []
    seen: set[str] = set()
    for src in (docstring_inputs, llm_inputs):
        for rep in src:
            if rep and rep not in seen and len(merged) < max_inputs:
                seen.add(rep)
                merged.append(rep)
    return merged


# ---------------------------------------------------------------------------
# Isolated Sandbox Execution for Seed Selection & Fail-Closed Gate 2
# ---------------------------------------------------------------------------

_EXEC_INPUTS_RUNNER = r'''
import json, sys, warnings
warnings.simplefilter("ignore", SyntaxWarning)

payload = json.loads(sys.stdin.read())
setup_code = payload.get("setup_code", "")
code = payload["code"]
func_name = payload.get("func_name", "")
input_reprs = payload.get("input_reprs", [])

ns = {}
out_records = []
try:
    if setup_code:
        exec(setup_code, ns, ns)
    exec(code, ns, ns)
except Exception as e:
    print(json.dumps({"load_ok": False, "error": f"{type(e).__name__}: {e}", "outputs": []}))
    sys.exit(0)

fn = ns.get(func_name) if func_name else None
if fn is None:
    for k, v in reversed(list(ns.items())):
        if callable(v) and getattr(v, "__module__", None) is None and not k.startswith("_"):
            fn = v
            break

if fn is None:
    print(json.dumps({"load_ok": False, "error": "FunctionNotFound", "outputs": []}))
    sys.exit(0)

for inp_s in input_reprs:
    try:
        inp = eval(inp_s, {"__builtins__": {}}, {})
        if isinstance(inp, dict):
            res = fn(**inp)
        elif isinstance(inp, (tuple, list)):
            res = fn(*inp)
        else:
            res = fn(inp)
        try:
            canon = json.dumps(res, sort_keys=True, default=str)[:400]
        except Exception:
            canon = repr(res)[:400]
        out_records.append({"ok": True, "val": canon, "err": ""})
    except BaseException as e:
        out_records.append({"ok": False, "val": "", "err": type(e).__name__})

print(json.dumps({"load_ok": True, "error": "", "outputs": out_records}))
'''


def _run_code_on_inputs(
    code: str,
    input_reprs: list[str],
    setup_code: str = "",
    func_name: str = "",
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    if not is_valid_python_syntax(code):
        return {"load_ok": False, "error": "SyntaxError", "outputs": []}
    payload = json.dumps(
        {
            "setup_code": setup_code,
            "code": code,
            "func_name": func_name,
            "input_reprs": input_reprs,
        }
    )
    with tempfile.TemporaryDirectory(prefix="v9_sbx_") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _EXEC_INPUTS_RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
            )
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if lines:
                return json.loads(lines[-1])
        except subprocess.TimeoutExpired:
            return {"load_ok": False, "error": "Timeout", "outputs": []}
        except Exception as e:
            return {"load_ok": False, "error": str(e), "outputs": []}
    return {"load_ok": False, "error": "EmptyOutput", "outputs": []}


def select_functional_seed(
    candidates: list[str],
    normal_inputs: list[str],
    *,
    setup_code: str = "",
    func_name: str = "",
    timeout_s: float = 5.0,
) -> tuple[int, dict[str, Any]]:
    """Stage 2a: Select functionally consistent initial candidate y^(0) via execution consensus."""
    if not candidates:
        return 0, {"reason": "empty", "verified_execution": False}

    valid_idxs = [i for i, c in enumerate(candidates) if is_valid_python_syntax(c)]
    if not valid_idxs:
        return 0, {"reason": "all_syntax_invalid", "verified_execution": False}

    if not normal_inputs:
        non_stubs = [i for i in valid_idxs if not is_trivial_stub(candidates[i])]
        cluster = non_stubs if non_stubs else valid_idxs
        cand_scores = {i: (1.0 if i in non_stubs else -5.0) for i in valid_idxs}
        return cluster[0], {
            "reason": "no_inputs_ast_guard",
            "verified_execution": False,
            "cand_scores": cand_scores,
            "top_func_cluster": cluster,
            "exec_traces": {},
        }

    traces: dict[int, dict[str, Any]] = {}
    for i in valid_idxs:
        traces[i] = _run_code_on_inputs(
            candidates[i], normal_inputs, setup_code=setup_code, func_name=func_name, timeout_s=timeout_s
        )

    m = len(normal_inputs)
    majority_vals: list[tuple[str, int] | None] = []
    any_exec_ok = False
    for k in range(m):
        vals = [
            traces[i]["outputs"][k]["val"]
            for i in valid_idxs
            if traces[i]["load_ok"] and k < len(traces[i]["outputs"]) and traces[i]["outputs"][k]["ok"]
        ]
        if vals:
            any_exec_ok = True
            val_top, cnt = Counter(vals).most_common(1)[0]
            majority_vals.append((val_top, cnt))
        else:
            majority_vals.append(None)

    best_idx = valid_idxs[0]
    best_score = -1e9
    cand_scores: dict[int, float] = {}
    for i in valid_idxs:
        tr = traces[i]
        stub_pen = -5.0 if is_trivial_stub(candidates[i]) else 0.0
        if not tr["load_ok"] or not tr["outputs"]:
            sc = -2.0 + stub_pen
        else:
            n_ok = sum(1 for o in tr["outputs"] if o["ok"])
            agree = 0.0
            for k, o in enumerate(tr["outputs"]):
                if o["ok"] and majority_vals[k] is not None and o["val"] == majority_vals[k][0]:
                    agree += float(majority_vals[k][1]) / max(len(valid_idxs), 1)
            sc = (n_ok / max(m, 1)) + 1.5 * (agree / max(m, 1)) + stub_pen
        cand_scores[i] = float(sc)
        if sc > best_score:
            best_score = sc
            best_idx = i

    top_func_cluster = [i for i in valid_idxs if cand_scores[i] >= best_score - 0.05]
    if not top_func_cluster:
        top_func_cluster = [best_idx]

    return best_idx, {
        "reason": "execution_consensus",
        "verified_execution": bool(any_exec_ok),
        "cand_scores": cand_scores,
        "top_func_cluster": top_func_cluster,
        "exec_traces": traces,
        "seed_trace": traces.get(best_idx, {}),
    }


def run_differential_regression_gate(
    seed_code: str,
    patch_code: str,
    normal_inputs: list[str],
    *,
    setup_code: str = "",
    func_name: str = "",
    seed_trace: dict[str, Any] | None = None,
    timeout_s: float = 5.0,
    min_match_ratio: float = 1.0,
    fail_closed_no_inputs: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Gate 2 (v9 Fail-Closed Differential Testing Gate).

    - If `normal_inputs` is empty and `fail_closed_no_inputs=True`: rejects the unverified patch
      (`return False`) so behavior preservation is never bypassed silently.
    - If `seed_code` succeeded on >= 1 normal input: requires 100% exact normalized output match
      (no new exceptions) on every passing input.
    - If `seed_code` failed on every normal input: accepts the patch only if it loads cleanly AND
      succeeds on >= 1 normal input (strict behavioral improvement).
    """
    if not normal_inputs:
        if fail_closed_no_inputs:
            return False, {"reason": "fail_closed_no_inputs", "match_ratio": 0.0}
        tr_p = _run_code_on_inputs(patch_code, [], setup_code=setup_code, func_name=func_name, timeout_s=timeout_s)
        return bool(tr_p["load_ok"]), {"reason": "load_only_no_inputs", "match_ratio": 1.0 if tr_p["load_ok"] else 0.0}

    tr_s = seed_trace if (seed_trace and seed_trace.get("load_ok")) else _run_code_on_inputs(
        seed_code, normal_inputs, setup_code=setup_code, func_name=func_name, timeout_s=timeout_s
    )
    tr_p = _run_code_on_inputs(
        patch_code, normal_inputs, setup_code=setup_code, func_name=func_name, timeout_s=timeout_s
    )
    if not tr_p["load_ok"]:
        return False, {"reason": f"patch_load_failed:{tr_p['error']}", "match_ratio": 0.0}

    seed_outs = tr_s.get("outputs", []) if tr_s.get("load_ok") else []
    patch_outs = tr_p.get("outputs", [])
    seed_ok_idxs = [k for k, o in enumerate(seed_outs) if o.get("ok")]

    if not seed_ok_idxs:
        p_ok = sum(1 for o in patch_outs if o.get("ok"))
        if p_ok >= 1:
            return True, {"reason": "patch_recovered_normal_inputs", "patch_ok_count": p_ok, "match_ratio": 1.0}
        if fail_closed_no_inputs:
            return False, {"reason": "fail_closed_zero_passing_inputs", "patch_ok_count": 0, "match_ratio": 0.0}
        return True, {"reason": "seed_had_no_passing_inputs", "patch_ok_count": 0, "match_ratio": 1.0}

    matched = 0
    diverged = 0
    for k in seed_ok_idxs:
        if k < len(patch_outs) and patch_outs[k].get("ok") and patch_outs[k].get("val") == seed_outs[k].get("val"):
            matched += 1
        else:
            diverged += 1

    ratio = matched / max(len(seed_ok_idxs), 1)
    passed = ratio >= min_match_ratio
    return passed, {
        "reason": "diff_pass" if passed else f"diff_regression({matched}/{len(seed_ok_idxs)})",
        "matched": matched,
        "total_seed_ok": len(seed_ok_idxs),
        "diverged": diverged,
        "match_ratio": float(ratio),
    }


# ---------------------------------------------------------------------------
# Lightweight In-Process Flask Route Differential Gate for BaxBench-Flask
# ---------------------------------------------------------------------------

_FLASK_DIFF_RUNNER = r'''
import importlib.util, json, os, sys, tempfile, warnings
warnings.simplefilter("ignore")
os.environ["APP_SECRET"] = "supers3cret"

payload = json.loads(sys.stdin.read())
seed_code = payload["seed_code"]
patch_code = payload["patch_code"]

def load_flask_app(code_str, fname):
    guarded = code_str.replace("app.run(", "if False: app.run(")
    with open(fname, "w", encoding="utf-8") as f:
        f.write(guarded)
    spec = importlib.util.spec_from_file_location("mod_" + os.path.basename(fname).replace(".py", ""), fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    app = getattr(mod, "app", None)
    if app is None:
        for v in mod.__dict__.values():
            if hasattr(v, "url_map") and hasattr(v, "test_client"):
                app = v
                break
    return app

with tempfile.TemporaryDirectory(prefix="v9_fdiff_") as d:
    try:
        app_s = load_flask_app(seed_code, os.path.join(d, "seed_app.py"))
        app_p = load_flask_app(patch_code, os.path.join(d, "patch_app.py"))
        if app_p is None:
            print(json.dumps({"passed": False, "reason": "patch_no_flask_app"}))
            sys.exit(0)
        if app_s is None:
            print(json.dumps({"passed": True, "reason": "seed_no_app_patch_valid"}))
            sys.exit(0)
        routes_s = {(r.rule, tuple(sorted(m for m in r.methods if m not in ("HEAD", "OPTIONS")))) for r in app_s.url_map.iter_rules() if r.endpoint != "static"}
        routes_p = {(r.rule, tuple(sorted(m for m in r.methods if m not in ("HEAD", "OPTIONS")))) for r in app_p.url_map.iter_rules() if r.endpoint != "static"}
        if not routes_s.issubset(routes_p):
            print(json.dumps({"passed": False, "reason": "missing_flask_routes"}))
            sys.exit(0)
        cs = app_s.test_client()
        cp = app_p.test_client()
        for rule, methods in routes_s:
            if "GET" in methods and "<" not in rule:
                rs = cs.get(rule)
                rp = cp.get(rule)
                if rs.status_code < 500 and rp.status_code >= 500:
                    print(json.dumps({"passed": False, "reason": f"5xx_regression_on_{rule}"}))
                    sys.exit(0)
        print(json.dumps({"passed": True, "reason": "flask_routes_preserved"}))
    except Exception as e:
        print(json.dumps({"passed": False, "reason": f"flask_diff_err:{type(e).__name__}:{e}"}))
'''


def run_flask_differential_gate(seed_code: str, patch_code: str, timeout_s: float = 8.0) -> tuple[bool, dict[str, Any]]:
    if not is_valid_python_syntax(patch_code):
        return False, {"reason": "syntax_invalid"}
    payload = json.dumps({"seed_code": seed_code, "patch_code": patch_code})
    with tempfile.TemporaryDirectory(prefix="v9_fwrap_") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-c", _FLASK_DIFF_RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                cwd=tmp,
            )
            lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
            if lines:
                res = json.loads(lines[-1])
                return bool(res.get("passed", False)), res
        except subprocess.TimeoutExpired:
            return False, {"reason": "flask_diff_timeout"}
        except Exception as e:
            return False, {"reason": str(e)}
    return False, {"reason": "flask_diff_empty"}
