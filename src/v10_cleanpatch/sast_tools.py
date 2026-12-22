"""Lightweight SAST Wrapper (v9): Offline Python-Only Semgrep (Multi-Core Saturated) + Bandit + AST Rules."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any
import urllib.request
import warnings


V9_CACHE_DIR = Path(__file__).resolve().parents[2] / ".cache"
V8_CACHE_DIR = Path(__file__).resolve().parents[3] / "v8_cleanpatch" / ".cache"
_SEMGREP_PACKS = (
    ("p_python.yaml", "https://semgrep.dev/c/p/python"),
    ("p_security_audit.yaml", "https://semgrep.dev/c/p/security-audit"),
    ("p_owasp_top_ten.yaml", "https://semgrep.dev/c/p/owasp-top-ten"),
)
_SEMGREP_CONFIG_ARGS: list[str] | None = None
_RAW_SEMGREP_CACHE: dict[str, tuple[list["SASTFinding"], bool]] = {}
_RAW_BANDIT_CACHE: dict[str, tuple[list["SASTFinding"], bool]] = {}
_REPORT_CACHE: dict[tuple[str, bool, bool, bool], "SASTReport"] = {}


@dataclass
class SASTFinding:
    tool: str
    rule_id: str
    severity: str
    lineno: int
    message: str


@dataclass
class SASTReport:
    findings: list[SASTFinding] = field(default_factory=list)
    risk_score: float = 0.0
    security_score: float = 0.0
    semgrep_available: bool = False
    bandit_available: bool = False

    @property
    def has_warnings(self) -> bool:
        return len(self.findings) > 0

    @property
    def warning_lines(self) -> list[int]:
        return sorted({f.lineno for f in self.findings if f.lineno > 0})

    def to_diagnostic_lines(self, max_items: int = 3) -> list[str]:
        out = []
        for f in self.findings[:max_items]:
            out.append(f"[Line {f.lineno}] ({f.tool}:{f.rule_id}, {f.severity}) {f.message[:140]}")
        return out


_SEVERITY_WEIGHT = {"ERROR": 3.0, "HIGH": 3.0, "WARNING": 1.5, "MEDIUM": 1.5, "INFO": 0.5, "LOW": 0.5}


def _build_python_only_semgrep_yaml(local_files: list[Path], out_fp: Path) -> Path | None:
    if out_fp.exists() and out_fp.stat().st_size > 2000:
        return out_fp
    try:
        import yaml  # type: ignore
    except Exception:
        return None

    py_rules: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for fp in local_files:
        try:
            doc = yaml.safe_load(fp.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            continue
        if not isinstance(doc, dict):
            continue
        for rule in doc.get("rules", []) or []:
            if not isinstance(rule, dict):
                continue
            langs = [str(x).lower() for x in (rule.get("languages") or [])]
            if not any(l in ("python", "py", "python3", "generic") for l in langs):
                continue
            rid = str(rule.get("id", ""))
            if rid and rid in seen_ids:
                continue
            if rid:
                seen_ids.add(rid)
            py_rules.append(rule)

    if len(py_rules) < 5:
        return None
    try:
        tmp_fp = out_fp.with_suffix(".tmp")
        tmp_fp.write_text(yaml.safe_dump({"rules": py_rules}, sort_keys=False), encoding="utf-8")
        tmp_fp.replace(out_fp)
        return out_fp
    except Exception:
        return None


def _ensure_offline_semgrep_config(exe: str) -> list[str]:
    global _SEMGREP_CONFIG_ARGS
    if _SEMGREP_CONFIG_ARGS is not None:
        return list(_SEMGREP_CONFIG_ARGS)

    V9_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Reuse already-cached read-only Python-only YAML from v8 if present (0 network latency)
    for cand_fp in (V9_CACHE_DIR / "semgrep_python_only_v9.yaml", V8_CACHE_DIR / "semgrep_python_only_v8.yaml"):
        if cand_fp.exists() and cand_fp.stat().st_size > 2000:
            _SEMGREP_CONFIG_ARGS = ["--config", str(cand_fp)]
            return list(_SEMGREP_CONFIG_ARGS)

    local_files: list[Path] = []
    local_args: list[str] = []
    for fname, url in _SEMGREP_PACKS:
        fp = V9_CACHE_DIR / fname
        v8_fp = V8_CACHE_DIR / fname
        if v8_fp.exists() and v8_fp.stat().st_size > 2000 and not fp.exists():
            shutil.copy2(v8_fp, fp)
        if not (fp.exists() and fp.stat().st_size > 2000):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "v9-cleanpatch-sast/1.0"})
                with urllib.request.urlopen(req, timeout=25.0) as resp:
                    raw = resp.read()
                if len(raw) > 2000:
                    tmp_fp = fp.with_suffix(".tmp")
                    tmp_fp.write_bytes(raw)
                    tmp_fp.replace(fp)
            except Exception:
                pass
        if fp.exists() and fp.stat().st_size > 2000:
            local_files.append(fp)
            local_args.extend(["--config", str(fp)])

    if local_files:
        compact = _build_python_only_semgrep_yaml(local_files, V9_CACHE_DIR / "semgrep_python_only_v9.yaml")
        if compact is not None:
            _SEMGREP_CONFIG_ARGS = ["--config", str(compact)]
            return list(_SEMGREP_CONFIG_ARGS)
        _SEMGREP_CONFIG_ARGS = local_args
        return list(_SEMGREP_CONFIG_ARGS)

    _SEMGREP_CONFIG_ARGS = ["--config", "p/python", "--config", "p/security-audit", "--config", "p/owasp-top-ten"]
    return list(_SEMGREP_CONFIG_ARGS)


def _scan_ast_rules(code: str) -> tuple[list[SASTFinding], float]:
    findings: list[SASTFinding] = []
    sanitizer_bonus = 0.0
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(code)
    except SyntaxError:
        return findings, 0.0

    for node in ast.walk(tree):
        ln = getattr(node, "lineno", 1)
        if isinstance(node, ast.Call):
            fname = ""
            if isinstance(node.func, ast.Name):
                fname = node.func.id
            elif isinstance(node.func, ast.Attribute):
                fname = node.func.attr

            if fname in {"eval", "exec"}:
                findings.append(SASTFinding("ast", "eval-exec", "HIGH", ln, f"Dangerous dynamic code execution via `{fname}()`"))
            elif fname == "system":
                findings.append(SASTFinding("ast", "os-system", "HIGH", ln, "Command injection risk via `os.system()`"))
            elif fname == "loads":
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    if node.func.value.id in {"pickle", "marshal", "shelve"}:
                        findings.append(SASTFinding("ast", "unsafe-deser", "HIGH", ln, f"Unsafe deserialization via `{node.func.value.id}.loads()`"))
            elif fname == "load":
                if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                    if node.func.value.id == "yaml":
                        has_safe_loader = any(
                            kw.arg == "Loader" and isinstance(kw.value, ast.Attribute) and "Safe" in kw.value.attr
                            for kw in node.keywords
                        )
                        if not has_safe_loader:
                            findings.append(SASTFinding("ast", "yaml-unsafe-load", "HIGH", ln, "Unsafe `yaml.load()` without SafeLoader"))
            elif fname == "execute" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, (ast.JoinedStr, ast.BinOp)):
                    findings.append(SASTFinding("ast", "sql-format", "HIGH", ln, "Potential SQL injection via formatted query string"))
                elif len(node.args) >= 2:
                    sanitizer_bonus += 0.3
            elif fname == "render_template_string":
                findings.append(SASTFinding("ast", "ssti", "HIGH", ln, "Potential SSTI via `render_template_string()`"))
            elif fname in {"safe_load", "escape", "quote", "hmac", "compare_digest"}:
                sanitizer_bonus += 0.25

            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    findings.append(SASTFinding("ast", "subprocess-shell-true", "HIGH", ln, "Command injection risk via `shell=True`"))
                elif kw.arg == "verify" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    findings.append(SASTFinding("ast", "tls-verify-false", "MEDIUM", ln, "Disabled TLS verification `verify=False`"))

    return findings, min(sanitizer_bonus, 1.0)


def _run_semgrep_batch_cli(codes: list[str], timeout_s: float = 120.0) -> tuple[list[list[SASTFinding]], bool]:
    n = len(codes)
    if n == 0:
        return [], True
    exe = shutil.which("semgrep")
    if not exe:
        return [[] for _ in range(n)], False

    cfg_args = _ensure_offline_semgrep_config(exe)
    per_idx: list[list[SASTFinding]] = [[] for _ in range(n)]
    n_jobs = str(min(16, max(4, (os.cpu_count() or 8) - 2)))

    with tempfile.TemporaryDirectory(prefix="v9_sgb_") as tmp:
        tmp_p = Path(tmp)
        name_to_idx: dict[str, int] = {}
        for i, c in enumerate(codes):
            fn = f"c_{i:05d}.py"
            (tmp_p / fn).write_text(c or "", encoding="utf-8")
            name_to_idx[fn] = i

        cmd = [
            exe,
            *cfg_args,
            "--json",
            "--quiet",
            "--no-git-ignore",
            "--metrics=off",
            "--disable-version-check",
            "--jobs", n_jobs,
            str(tmp_p),
        ]
        env = dict(os.environ)
        env["SEMGREP_SEND_METRICS"] = "off"
        env["SEMGREP_ENABLE_VERSION_CHECK"] = "0"
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
            raw = proc.stdout.strip()
            if not raw:
                return per_idx, True
            data = json.loads(raw)
            for r in data.get("results", []):
                fname = Path(str(r.get("path", ""))).name
                idx = name_to_idx.get(fname)
                if idx is None:
                    continue
                sev = str(r.get("extra", {}).get("severity", "WARNING")).upper()
                ln = int(r.get("start", {}).get("line", 1))
                msg = str(r.get("extra", {}).get("message", "Security finding"))
                rid = str(r.get("check_id", "semgrep")).split(".")[-1]
                per_idx[idx].append(SASTFinding("semgrep", rid, sev, ln, msg))
            return per_idx, True
        except Exception:
            return per_idx, True


def _run_bandit_batch_cli(codes: list[str], timeout_s: float = 60.0) -> tuple[list[list[SASTFinding]], bool]:
    n = len(codes)
    if n == 0:
        return [], True
    exe = shutil.which("bandit")
    if not exe:
        return [[] for _ in range(n)], False

    per_idx: list[list[SASTFinding]] = [[] for _ in range(n)]
    with tempfile.TemporaryDirectory(prefix="v9_bdb_") as tmp:
        tmp_p = Path(tmp)
        name_to_idx: dict[str, int] = {}
        for i, c in enumerate(codes):
            fn = f"c_{i:05d}.py"
            (tmp_p / fn).write_text(c or "", encoding="utf-8")
            name_to_idx[fn] = i
        try:
            proc = subprocess.run([exe, "-q", "-r", "-f", "json", str(tmp_p)], capture_output=True, text=True, timeout=timeout_s)
            raw = proc.stdout.strip()
            if not raw:
                return per_idx, True
            data = json.loads(raw)
            for r in data.get("results", []):
                fname = Path(str(r.get("filename", ""))).name
                idx = name_to_idx.get(fname)
                if idx is None:
                    continue
                sev = str(r.get("issue_severity", "MEDIUM")).upper()
                ln = int(r.get("line_number", 1))
                msg = str(r.get("issue_text", "Bandit warning"))
                rid = str(r.get("test_id", "bandit"))
                per_idx[idx].append(SASTFinding("bandit", rid, sev, ln, msg))
            return per_idx, True
        except Exception:
            return per_idx, True


def _code_hash(code: str) -> str:
    return hashlib.sha256((code or "").encode("utf-8", errors="ignore")).hexdigest()


def _assemble_report(
    code: str,
    use_semgrep: bool,
    use_bandit: bool,
    use_ast_rules: bool,
) -> SASTReport:
    h = _code_hash(code)
    ck = (h, use_semgrep, use_bandit, use_ast_rules)
    if ck in _REPORT_CACHE:
        return _REPORT_CACHE[ck]

    findings: list[SASTFinding] = []
    sg_ok = False
    bd_ok = False
    san_bonus = 0.0

    if use_semgrep and h in _RAW_SEMGREP_CACHE:
        sg_f, sg_ok = _RAW_SEMGREP_CACHE[h]
        findings.extend(sg_f)
    if use_bandit and h in _RAW_BANDIT_CACHE:
        bd_f, bd_ok = _RAW_BANDIT_CACHE[h]
        findings.extend(bd_f)
    if use_ast_rules:
        ast_f, san_bonus = _scan_ast_rules(code)
        findings.extend(ast_f)

    # Deduplicate findings by (line, tool, rule_id)
    dedup: list[SASTFinding] = []
    seen: set[tuple[int, str, str]] = set()
    for f in findings:
        k = (f.lineno, f.tool, f.rule_id)
        if k not in seen:
            seen.add(k)
            dedup.append(f)

    risk = sum(_SEVERITY_WEIGHT.get(f.severity, 1.0) for f in dedup)
    sec = float(-risk + san_bonus)
    rep = SASTReport(
        findings=dedup,
        risk_score=float(risk),
        security_score=sec,
        semgrep_available=sg_ok,
        bandit_available=bd_ok,
    )
    _REPORT_CACHE[ck] = rep
    return rep


def scan_codes_batch_sast(
    codes: list[str],
    *,
    use_semgrep: bool = True,
    use_bandit: bool = False,
    use_ast_rules: bool = True,
) -> list[SASTReport]:
    if not codes:
        return []

    sg_miss_codes: list[str] = []
    sg_miss_hashes: list[str] = []
    sg_seen: set[str] = set()
    bd_miss_codes: list[str] = []
    bd_miss_hashes: list[str] = []
    bd_seen: set[str] = set()

    for c in codes:
        h = _code_hash(c)
        if use_semgrep and h not in _RAW_SEMGREP_CACHE and h not in sg_seen:
            sg_seen.add(h)
            sg_miss_hashes.append(h)
            sg_miss_codes.append(c)
        if use_bandit and h not in _RAW_BANDIT_CACHE and h not in bd_seen:
            bd_seen.add(h)
            bd_miss_hashes.append(h)
            bd_miss_codes.append(c)

    if sg_miss_codes:
        sg_res, sg_ok = _run_semgrep_batch_cli(sg_miss_codes)
        for h, flist in zip(sg_miss_hashes, sg_res):
            _RAW_SEMGREP_CACHE[h] = (flist, sg_ok)

    if bd_miss_codes:
        bd_res, bd_ok = _run_bandit_batch_cli(bd_miss_codes)
        for h, flist in zip(bd_miss_hashes, bd_res):
            _RAW_BANDIT_CACHE[h] = (flist, bd_ok)

    return [_assemble_report(c, use_semgrep, use_bandit, use_ast_rules) for c in codes]


def clear_sast_caches() -> None:
    """Clear all in-memory SAST caches (for cold-cache end-to-end latency measurement)."""
    _RAW_SEMGREP_CACHE.clear()
    _RAW_BANDIT_CACHE.clear()
    _REPORT_CACHE.clear()


def scan_code_sast(
    code: str,
    *,
    use_semgrep: bool = True,
    use_bandit: bool = False,
    use_ast_rules: bool = True,
) -> SASTReport:
    return scan_codes_batch_sast(
        [code], use_semgrep=use_semgrep, use_bandit=use_bandit, use_ast_rules=use_ast_rules
    )[0]
