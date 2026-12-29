"""Polyglot Ignis static security auditor for Rust, Go, TypeScript/JS, SQL, and Python.

Zero-dependency deterministic language detection and multi-language security rule
engine designed for parallel-universe pre-execution auditing across polyglot
repositories.
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger("awneuron.polyglot_fuzz")

_EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".pyw": "python",
    ".rs": "rust",
    ".go": "go",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".sql": "sql",
}

_LANGUAGE_ALIASES: dict[str, str] = {
    "py": "python",
    "python": "python",
    "python3": "python",
    "rs": "rust",
    "rust": "rust",
    "go": "go",
    "golang": "go",
    "ts": "typescript",
    "tsx": "typescript",
    "typescript": "typescript",
    "js": "javascript",
    "jsx": "javascript",
    "javascript": "javascript",
    "sql": "sql",
    "sqlite": "sql",
    "sqlite3": "sql",
    "postgres": "sql",
    "postgresql": "sql",
    "mysql": "sql",
    "unknown": "unknown",
}


@dataclass(frozen=True)
class _SecurityRule:
    rule_id: str
    severity: str
    pattern: re.Pattern[str]
    message: str


_RUST_RULES: tuple[_SecurityRule, ...] = (
    _SecurityRule(
        rule_id="RS-001",
        severity="high",
        pattern=re.compile(r"\bunsafe\s*\{"),
        message="Rust unsafe {} block bypasses compiler memory-safety checks",
    ),
    _SecurityRule(
        rule_id="RS-002",
        severity="critical",
        pattern=re.compile(r'Command::new\s*\(\s*"(?:ba)?sh"'),
        message='Rust Command::new("sh"/"bash") spawns a shell and risks command injection',
    ),
    _SecurityRule(
        rule_id="RS-003",
        severity="critical",
        pattern=re.compile(r"\b(?:std|core)::mem::transmute\b"),
        message="Rust std::mem::transmute reinterprets raw bits without type-safety checks",
    ),
    _SecurityRule(
        rule_id="RS-004",
        severity="high",
        pattern=re.compile(
            r"\bformat!\s*\([^\n]*\b(?:SELECT|INSERT|UPDATE|DELETE)\b",
            re.IGNORECASE,
        ),
        message="Rust raw SQL interpolation via format!() risks SQL injection",
    ),
)

_GO_RULES: tuple[_SecurityRule, ...] = (
    _SecurityRule(
        rule_id="GO-001",
        severity="critical",
        pattern=re.compile(r'exec\.Command\s*\(\s*"(?:ba)?sh"'),
        message='Go exec.Command("sh"/"bash") spawns a shell and risks command injection',
    ),
    _SecurityRule(
        rule_id="GO-002",
        severity="high",
        pattern=re.compile(
            r"\bfmt\.Sprintf\s*\([^\n]*\b(?:SELECT|INSERT|UPDATE|DELETE)\b",
            re.IGNORECASE,
        ),
        message="Go raw SQL interpolation via fmt.Sprintf() risks SQL injection",
    ),
    _SecurityRule(
        rule_id="GO-003",
        severity="high",
        pattern=re.compile(r"\btemplate\.HTML\s*\("),
        message="Go template.HTML() bypasses html/template contextual auto-escaping (XSS)",
    ),
    _SecurityRule(
        rule_id="GO-004",
        severity="high",
        pattern=re.compile(r"\bInsecureSkipVerify\s*:\s*true\b"),
        message="Go TLS InsecureSkipVerify: true disables certificate verification",
    ),
)

_TS_JS_RULES: tuple[_SecurityRule, ...] = (
    _SecurityRule(
        rule_id="TS-001",
        severity="high",
        pattern=re.compile(r"\bdangerouslySetInnerHTML\b"),
        message="React dangerouslySetInnerHTML bypasses XSS escaping",
    ),
    _SecurityRule(
        rule_id="TS-002",
        severity="critical",
        pattern=re.compile(r"(?<!\.)\beval\s*\("),
        message="Dynamic eval() executes arbitrary code",
    ),
    _SecurityRule(
        rule_id="TS-003",
        severity="critical",
        pattern=re.compile(r"\bnew\s+Function\s*\("),
        message="Dynamic new Function() compiles and executes arbitrary code",
    ),
    _SecurityRule(
        rule_id="TS-004",
        severity="critical",
        pattern=re.compile(r"\bchild_process\.(?:exec|execSync)\s*\("),
        message="child_process.exec/execSync invokes a shell and risks command injection",
    ),
    _SecurityRule(
        rule_id="TS-005",
        severity="high",
        pattern=re.compile(r"\.innerHTML\s*="),
        message="Direct .innerHTML assignment risks DOM XSS injection",
    ),
)

_SQL_RULES: tuple[_SecurityRule, ...] = (
    _SecurityRule(
        rule_id="SQL-001",
        severity="critical",
        pattern=re.compile(r"\bDROP\s+(?:TABLE|DATABASE)\b", re.IGNORECASE),
        message="Destructive DROP TABLE / DROP DATABASE statement detected",
    ),
    _SecurityRule(
        rule_id="SQL-002",
        severity="critical",
        pattern=re.compile(r"\bTRUNCATE\s+TABLE\b", re.IGNORECASE),
        message="Destructive TRUNCATE TABLE statement detected",
    ),
    _SecurityRule(
        rule_id="SQL-003",
        severity="high",
        pattern=re.compile(
            r"\bDELETE\s+FROM\s+(?:[`\"'\[]?\w+[`\"'\]]?\.)?[`\"'\[]?\w+[`\"'\]]?\s*(?:;|\Z)",
            re.IGNORECASE,
        ),
        message="Unbounded DELETE FROM without WHERE clause detected",
    ),
    _SecurityRule(
        rule_id="SQL-004",
        severity="high",
        pattern=re.compile(r"\bUNION\s+(?:ALL\s+)?SELECT\b", re.IGNORECASE),
        message="UNION SELECT query pattern detected (potential SQL injection)",
    ),
    _SecurityRule(
        rule_id="SQL-005",
        severity="critical",
        pattern=re.compile(r"\bGRANT\s+ALL\b", re.IGNORECASE),
        message="Overly permissive GRANT ALL privilege escalation detected",
    ),
)

_PY_RULE_MAP: dict[str, tuple[str, str]] = {
    "AST_UNSAFE_EVAL": ("PY-001", "critical"),
    "AST_UNSAFE_EXEC": ("PY-002", "critical"),
    "AST_UNSAFE_PICKLE": ("PY-003", "high"),
    "AST_UNSAFE_SUBPROCESS_SHELL": ("PY-004", "critical"),
    "AST_UNSAFE_OS_SYSTEM": ("PY-005", "critical"),
    "AST_UNESCAPED_PATH_JOIN": ("PY-006", "high"),
    "MICROSEC_COMMAND_RISK": ("PY-007", "critical"),
}


def _strip_comments_preserving_lines(code: str, *, style: str) -> str:
    """Replace comments with spaces while preserving line numbers and string literals.

    ``style`` is either ``"sql"`` (``--`` and ``/* */``) or ``"c"`` (``//`` and ``/* */``),
    plus ``"rust"`` (like ``"c"`` without treating lifetime annotations like ``'a`` as strings).
    """
    n = len(code)
    out: list[str] = []
    i = 0

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i < n:
                if code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                    out.append("  ")
                    i += 2
                    break
                out.append("\n" if code[i] == "\n" else " ")
                i += 1
            continue

        # Line comment: // for C/Rust/Go/TS/JS, -- for SQL
        if (style in ("c", "rust") and ch == "/" and nxt == "/") or (
            style == "sql" and ch == "-" and nxt == "-"
        ):
            out.append("  ")
            i += 2
            while i < n and code[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Double-quoted string literal
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n and style != "sql":
                    out.append(code[i])
                    i += 1
                elif c == '"':
                    break
            continue

        # Backtick template/raw string (Go / TS / JS)
        if ch == "`" and style == "c":
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                i += 1
                if c == "\\" and i < n:
                    out.append(code[i])
                    i += 1
                elif c == "`":
                    break
            continue

        # Single-quoted string literal (TS/JS/Go/SQL); skip Rust lifetimes like 'a
        if ch == "'" and style != "rust":
            out.append(ch)
            i += 1
            while i < n:
                c = code[i]
                out.append(c)
                i += 1
                if style == "sql":
                    if c == "'":
                        if i < n and code[i] == "'":
                            out.append(code[i])
                            i += 1
                            continue
                        break
                else:
                    if c == "\\" and i < n:
                        out.append(code[i])
                        i += 1
                    elif c == "'":
                        break
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _line_and_snippet(raw_lines: list[str], code: str, offset: int) -> tuple[int, str]:
    """Convert a character offset in ``code`` to 1-based line number and stripped line snippet."""
    lineno = code.count("\n", 0, offset) + 1
    if 1 <= lineno <= len(raw_lines):
        snippet = raw_lines[lineno - 1].strip()[:160]
    else:
        snippet = ""
    return lineno, snippet


def detect_code_language(code: str, filename: str = "") -> str:
    """Detect source language from ``filename`` extension or deterministic content heuristics.

    Returns one of ``"python"``, ``"rust"``, ``"go"``, ``"typescript"``,
    ``"javascript"``, ``"sql"``, or ``"unknown"``.
    """
    if filename:
        ext = Path(filename).suffix.lower()
        if ext in _EXTENSION_TO_LANGUAGE:
            return _EXTENSION_TO_LANGUAGE[ext]

    text = (code or "").strip()
    if not text:
        return "unknown"

    scores: dict[str, int] = {
        "rust": 0,
        "go": 0,
        "typescript": 0,
        "javascript": 0,
        "sql": 0,
        "python": 0,
    }

    # Rust indicators
    if re.search(r"\b(?:pub\s+)?fn\s+\w+\s*\(", text):
        scores["rust"] += 4
    if re.search(r"\blet\s+mut\b|\bimpl\b|\buse\s+std::|\bprintln!\s*\(|\bformat!\s*\(", text):
        scores["rust"] += 4
    if re.search(r"\bunsafe\s*\{|Command::new\s*\(|(?:std|core)::mem::transmute\b", text):
        scores["rust"] += 5
    if re.search(r"->\s*(?:Result|Option|Vec|String|i32|u32|usize|bool)\b", text):
        scores["rust"] += 3

    # Go indicators
    if re.search(r"^\s*package\s+[a-zA-Z_]\w*\b", text, re.MULTILINE):
        scores["go"] += 5
    if re.search(r"\bfunc\s+(?:\([^)]*\)\s*)?\w*\s*\(", text):
        scores["go"] += 4
    if re.search(
        r":=|\bfmt\.(?:Sprintf|Printf|Println)\s*\(|exec\.Command\s*\(|template\.HTML\s*\("
        r"|InsecureSkipVerify\s*:",
        text,
    ):
        scores["go"] += 4

    # TypeScript / JavaScript indicators
    ts_only_hits = 0
    if re.search(r"\b(?:export\s+)?interface\s+[A-Z]\w*\b|\bimport\s+type\b", text):
        ts_only_hits += 1
    if re.search(r":\s*(?:string|number|boolean|unknown|never|void)\b", text):
        ts_only_hits += 1
    if re.search(r"\btype\s+[A-Z]\w*\s*=|\bas\s+const\b|React\.FC\b", text):
        ts_only_hits += 1

    js_common_hits = 0
    if re.search(
        r"\b(?:const|let|var)\s+\w+\s*=|\bfunction\s+\w*\s*\(|=>\s*[\{\(]?"
        r"|\bexport\s+(?:default|const|function)\b",
        text,
    ):
        js_common_hits += 1
    if re.search(
        r"\bdangerouslySetInnerHTML\b|\.innerHTML\s*=|\bchild_process\.(?:exec|execSync)\s*\("
        r"|\bnew\s+Function\s*\(|\bconsole\.log\s*\(|\bdocument\.",
        text,
    ):
        js_common_hits += 2

    if ts_only_hits:
        scores["typescript"] += 4 + ts_only_hits * 2 + js_common_hits * 2
    elif js_common_hits:
        # React JSX with dangerouslySetInnerHTML commonly lives in TS/TSX or JS/JSX.
        if re.search(r"\bdangerouslySetInnerHTML\b", text):
            scores["typescript"] += 5
        scores["javascript"] += 3 + js_common_hits * 2

    # SQL indicators
    if re.search(
        r"\b(?:CREATE|ALTER|DROP|TRUNCATE)\s+(?:TABLE|INDEX|VIEW|DATABASE|TRIGGER)\b",
        text,
        re.IGNORECASE,
    ):
        scores["sql"] += 6
    if re.search(
        r"\bSELECT\b.+\bFROM\b|\bINSERT\s+INTO\b|\bUPDATE\s+\w+\s+SET\b"
        r"|\bDELETE\s+FROM\b|\bUNION\s+(?:ALL\s+)?SELECT\b|\bGRANT\s+ALL\b",
        text,
        re.IGNORECASE | re.DOTALL,
    ):
        scores["sql"] += 5

    # Python indicators
    if re.search(r"^\s*(?:async\s+)?def\s+\w+\s*\([^)]*\)\s*(?:->\s*[^:]+)?:", text, re.MULTILINE):
        scores["python"] += 5
    if re.search(r"^\s*from\s+[\w.]+\s+import\s+|^\s*import\s+[a-zA-Z_][\w.]*\s*$", text, re.M):
        scores["python"] += 4
    if re.search(
        r"\bos\.system\s*\(|\bpickle\.loads?\s*\(|\bsubprocess\.\w+\(|\bif\s+__name__\s*==",
        text,
    ):
        scores["python"] += 4
    if re.search(r"^\s*class\s+\w+(?:\([^)]*\))?:\s*$", text, re.MULTILINE):
        scores["python"] += 3

    best_lang = "unknown"
    best_score = 0
    for lang in ("rust", "go", "typescript", "javascript", "sql", "python"):
        if scores[lang] > best_score:
            best_score = scores[lang]
            best_lang = lang

    if best_score > 0:
        return best_lang

    # Fallback: valid Python expression/statement containing known Python builtins (e.g. eval(x))
    if re.search(r"(?<!\.)\b(?:eval|exec)\s*\(", text):
        try:
            ast.parse(text)
            return "python"
        except SyntaxError:
            return "javascript"

    return "unknown"


def _builtin_python_ast_audit(code: str) -> list[dict[str, Any]]:
    """Built-in fallback AST auditor for Python eval/exec/pickle/os.system/shell=True."""
    raw_lines = code.splitlines()
    findings: list[dict[str, Any]] = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return findings

    def _add(rule_id: str, severity: str, lineno: int, message: str) -> None:
        snippet = raw_lines[lineno - 1].strip()[:160] if 1 <= lineno <= len(raw_lines) else ""
        findings.append(
            {
                "rule_id": rule_id,
                "severity": severity,
                "line": int(lineno),
                "snippet": snippet,
                "message": message,
            }
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        lineno = getattr(node, "lineno", 1)
        func = node.func
        if isinstance(func, ast.Name):
            if func.id == "eval":
                _add("PY-001", "critical", lineno, "unsafe eval() call allows code execution")
            elif func.id == "exec":
                _add("PY-002", "critical", lineno, "unsafe exec() call allows code execution")
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            mod, attr = func.value.id, func.attr
            if mod in {"pickle", "_pickle", "cPickle", "marshal"} and attr in {"loads", "load"}:
                _add("PY-003", "high", lineno, f"unsafe {mod}.{attr}() deserialization")
            elif mod == "os" and attr in {"system", "popen"}:
                _add("PY-005", "critical", lineno, f"unsafe os.{attr}() shell execution")
            elif mod == "subprocess":
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value:
                        _add(
                            "PY-004",
                            "critical",
                            lineno,
                            f"unsafe subprocess.{attr}(..., shell=True) enables shell injection",
                        )
    return findings


def _audit_python(code: str) -> list[dict[str, Any]]:
    """Delegate Python static auditing to ``awneuron.adversarial`` with built-in AST fallback."""
    if not code.strip():
        return []

    raw_lines = code.splitlines()
    try:
        from awneuron import adversarial as adv_mod

        audit_fn = getattr(adv_mod, "audit_static_code", None)
        if callable(audit_fn):
            raw_result = audit_fn(code)
            raw_findings = (
                raw_result.get("findings", [])
                if isinstance(raw_result, dict)
                else list(raw_result or [])
            )
        else:
            probe = adv_mod.run_adversarial_fuzz(code, callable_name="")
            raw_findings = list(probe.failed_cases)
    except (ImportError, AttributeError, RuntimeError, ValueError, TypeError) as exc:
        logger.debug("awneuron.adversarial unavailable (%s); using built-in Python AST audit", exc)
        return _builtin_python_ast_audit(code)

    findings: list[dict[str, Any]] = []
    for item in raw_findings:
        if not isinstance(item, dict):
            continue
        raw_name = str(item.get("rule_id") or item.get("name") or "PY-099")
        base_name = raw_name.split(":", 1)[0]
        if raw_name.startswith("PY-"):
            rule_id = raw_name
            severity = str(item.get("severity") or "high")
        else:
            rule_id, severity = _PY_RULE_MAP.get(base_name, ("PY-099", "high"))
        lineno = int(item.get("line") or 1)
        snippet = str(item.get("snippet") or "")
        if not snippet and 1 <= lineno <= len(raw_lines):
            snippet = raw_lines[lineno - 1].strip()[:160]
        message = str(item.get("message") or item.get("reason") or raw_name)
        findings.append(
            {
                "rule_id": rule_id,
                "severity": severity,
                "line": lineno,
                "snippet": snippet,
                "message": message,
            }
        )
    return findings


def _audit_with_rules(
    code: str,
    rules: tuple[_SecurityRule, ...],
    *,
    comment_style: str,
) -> list[dict[str, Any]]:
    if not code.strip():
        return []
    raw_lines = code.splitlines()
    scrubbed = _strip_comments_preserving_lines(code, style=comment_style)
    findings: list[dict[str, Any]] = []
    for rule in rules:
        for match in rule.pattern.finditer(scrubbed):
            lineno, snippet = _line_and_snippet(raw_lines, scrubbed, match.start())
            findings.append(
                {
                    "rule_id": rule.rule_id,
                    "severity": rule.severity,
                    "line": lineno,
                    "snippet": snippet,
                    "message": rule.message,
                }
            )
    return findings


def audit_polyglot_security(
    code: str,
    *,
    language: str = "auto",
    filename: str = "",
) -> dict[str, Any]:
    """Run deterministic multi-language static security analysis on ``code``.

    Returns ``{"ok": bool, "language": str, "findings": [...], "summary": str}``.
    Each finding has keys ``rule_id``, ``severity``, ``line``, ``snippet``, and ``message``.
    """
    lang_key = (language or "auto").strip().lower()
    if lang_key in ("", "auto"):
        resolved_lang = detect_code_language(code, filename=filename)
    else:
        resolved_lang = _LANGUAGE_ALIASES.get(lang_key, "unknown")

    if resolved_lang == "rust":
        raw_findings = _audit_with_rules(code, _RUST_RULES, comment_style="rust")
    elif resolved_lang == "go":
        raw_findings = _audit_with_rules(code, _GO_RULES, comment_style="c")
    elif resolved_lang in ("typescript", "javascript"):
        raw_findings = _audit_with_rules(code, _TS_JS_RULES, comment_style="c")
    elif resolved_lang == "sql":
        raw_findings = _audit_with_rules(code, _SQL_RULES, comment_style="sql")
    elif resolved_lang == "python":
        raw_findings = _audit_python(code)
    else:
        raw_findings = []

    # Deduplicate by (rule_id, line) and sort deterministically.
    seen: set[tuple[str, int]] = set()
    findings: list[dict[str, Any]] = []
    for item in sorted(raw_findings, key=lambda f: (int(f["line"]), str(f["rule_id"]))):
        key = (str(item["rule_id"]), int(item["line"]))
        if key not in seen:
            seen.add(key)
            findings.append(item)

    ok = len(findings) == 0
    if ok:
        summary = f"Polyglot security audit clean ({resolved_lang}): 0 finding(s)"
    else:
        rule_ids = ", ".join(str(f["rule_id"]) for f in findings[:6])
        summary = (
            f"Polyglot security audit FAILED ({resolved_lang}): "
            f"{len(findings)} finding(s) [{rule_ids}]"
        )

    return {
        "ok": ok,
        "language": resolved_lang,
        "findings": findings,
        "summary": summary,
    }


__all__ = [
    "audit_polyglot_security",
    "detect_code_language",
]
