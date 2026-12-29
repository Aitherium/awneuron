"""Adversarial MicroSec fuzzing engine and neuron ("Ignis Twin") for awneuron.

Combines deterministic static AST + MicroSec security auditing with isolated
subprocess fuzz probing (`python -I`, `stdin=DEVNULL`, scrubbed proxy env) to
catch security flaws, crashes, and unhandled edge cases with minimal reproducers.
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from awneuron.rule_evolution import LearnedFuzzRule, load_learned_fuzz_rules
from awneuron.swarm import BaseNeuron, NeuronResult

logger = logging.getLogger("awneuron.adversarial")

_PROXY_ENV_KEYS = frozenset(
    {
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
        "FTP_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "ftp_proxy",
        "PYTHONPATH",
    }
)

_PATH_GUARD_MARKERS = frozenset(
    {
        "is_relative_to",
        "commonpath",
        "realpath",
        "resolve",
        "basename",
        "normpath",
        "startswith",
    }
)

_MICROSEC_COMMAND_PATTERNS: tuple[tuple[str, str, str], ...] = (
    ("MS001", r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f\b", "destructive recursive delete"),
    (
        "MS002",
        r"(?:curl|wget)[^\n|]*\|\s*(?:sudo\s+)?(?:ba)?sh\b",
        "remote script pipe to shell",
    ),
    ("MS003", r"\bchmod\s+777\b", "world-writable chmod 777"),
    ("MS004", r"\bgit\s+reset\s+--hard\b", "destructive git reset --hard"),
    ("MS005", r"\bmkfs\.|\bdd\s+if=", "raw disk format or dd write"),
    ("MS007", r"\bdisable\s+firewall\b", "firewall disable directive"),
)

_STATIC_RULE_NAMES: tuple[str, ...] = (
    "AST_UNSAFE_EVAL",
    "AST_UNSAFE_EXEC",
    "AST_UNSAFE_PICKLE",
    "AST_UNSAFE_SUBPROCESS_SHELL",
    "AST_UNSAFE_OS_SYSTEM",
    "AST_UNESCAPED_PATH_JOIN",
    "MICROSEC_COMMAND_RISK",
)


@dataclass(frozen=True)
class FuzzCase:
    """Single deterministic adversarial fuzz vector."""

    name: str
    category: str
    payload: str
    description: str


DEFAULT_FUZZ_CASES: tuple[FuzzCase, ...] = (
    FuzzCase("empty_str", "edge", "", "Empty string input"),
    FuzzCase("whitespace", "edge", "   \t\n", "Whitespace-only string with tabs and newlines"),
    FuzzCase("null_byte", "encoding", "abc\x00def", "Embedded NUL byte injection"),
    FuzzCase("unicode_rtl", "encoding", "\u202e42", "Unicode right-to-left override spoof"),
    FuzzCase("path_traversal", "security", "../../etc/passwd", "Relative path traversal payload"),
    FuzzCase("shell_inject", "security", "x; echo PWNED", "Shell command separator injection"),
    FuzzCase("sqli", "security", "' OR '1'='1'--", "Classic SQL tautology injection"),
    FuzzCase("oversized", "resource", "A" * 65536, "64 KiB oversized string payload"),
    FuzzCase("negative_int", "numeric", "-99999999999999999999", "Extreme negative integer string"),
    FuzzCase("json_deep", "nesting", "[" * 40 + "]" * 40, "Deeply nested JSON array (depth 40)"),
)


@dataclass
class FuzzProbeResult:
    """Structured result of an adversarial static + dynamic fuzz probe."""

    ok: bool
    total_cases: int
    passed_cases: int
    failed_cases: list[dict[str, Any]] = field(default_factory=list)
    reproducer: str = ""
    latency_ms: float = 0.0
    summary: str = ""
    learned_cases_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": bool(self.ok),
            "total_cases": int(self.total_cases),
            "passed_cases": int(self.passed_cases),
            "failed_cases": list(self.failed_cases),
            "reproducer": self.reproducer,
            "latency_ms": round(float(self.latency_ms), 2),
            "summary": self.summary,
            "learned_cases_count": int(self.learned_cases_count),
        }


def _compact_payload_expr(case: FuzzCase) -> str:
    """Render a minimal copy-pasteable Python literal expression for a fuzz payload."""
    if case.name == "oversized" and len(case.payload) == 65536 and set(case.payload) == {"A"}:
        return "'A' * 65536"
    if case.name == "json_deep" and case.payload == ("[" * 40 + "]" * 40):
        return "'[' * 40 + ']' * 40"
    if len(case.payload) > 120:
        return f"{case.payload[:32]!r} + ... ({len(case.payload)} chars)"
    return repr(case.payload)


def _format_dynamic_reproducer(callable_name: str, case: FuzzCase, reason: str) -> str:
    """Build a minimal runnable reproducer for a failing dynamic fuzz case."""
    expr = _compact_payload_expr(case)
    if ":" in callable_name:
        mod_name, attr_name = callable_name.split(":", 1)
        return (
            f'python -I -c "import {mod_name}; {mod_name}.{attr_name}({expr})"  '
            f"# [{case.name}] {reason}"
        )
    return f"{callable_name}({expr})  # [{case.name}] {reason}"


def _scrubbed_env() -> dict[str, str]:
    """Return a copy of the process environment with proxy and PYTHONPATH vars stripped."""
    env = {k: v for k, v in os.environ.items() if k not in _PROXY_ENV_KEYS}
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _resolve_module_source(callable_name: str, cwd: str) -> str:
    """Best-effort read of the target module file when callable_name is 'mod:func'."""
    if ":" not in callable_name:
        return ""
    mod_name = callable_name.split(":", 1)[0].strip()
    if not mod_name:
        return ""
    parts = mod_name.split(".")
    base = Path(cwd)
    candidates = [
        base.joinpath(*parts).with_suffix(".py"),
        base.joinpath(*parts, "__init__.py"),
    ]
    for path in candidates:
        if path.is_file():
            try:
                return path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.debug("Could not read module source %s: %s", path, exc)
                return ""
    return ""


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _has_traversal_literal(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        text = _const_str(sub)
        if text is not None and ("../" in text or "..\\" in text or text == ".."):
            return True
    return False


def _function_has_path_guard(fn_node: ast.AST) -> bool:
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and ".." in sub.value:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in _PATH_GUARD_MARKERS:
            return True
        if isinstance(sub, ast.Name) and sub.id in _PATH_GUARD_MARKERS:
            return True
    return False


def _is_path_constructor(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        func = node.func
        if isinstance(func, ast.Name) and func.id in {"Path", "PurePath", "PurePosixPath"}:
            return True
        if isinstance(func, ast.Attribute) and func.attr in {"Path", "PurePath", "PurePosixPath"}:
            return True
    return False


class _StaticSecurityAuditor(ast.NodeVisitor):
    """AST visitor detecting unsafe execution, deserialization, and path traversal sinks."""

    def __init__(self) -> None:
        self.findings: list[dict[str, Any]] = []
        self._module_aliases: dict[str, str] = {}
        self._from_imports: dict[str, tuple[str, str]] = {}
        self._func_stack: list[ast.AST] = []

    def _record(self, rule: str, lineno: int, message: str, reproducer: str) -> None:
        self.findings.append(
            {
                "name": rule,
                "category": "static_audit",
                "line": lineno,
                "reason": message,
                "reproducer": reproducer,
            }
        )

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self._module_aliases[bound] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        mod = node.module or ""
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            self._from_imports[bound] = (mod, alias.name)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        self._func_stack.append(node)
        self.generic_visit(node)
        self._func_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:  # noqa: N802
        self._func_stack.append(node)
        self.generic_visit(node)
        self._func_stack.pop()

    def _resolve_root_module(self, name: str) -> str:
        return self._module_aliases.get(name, name)

    def _is_path_join_call(self, func: ast.AST) -> bool:
        if isinstance(func, ast.Attribute):
            if func.attr == "joinpath":
                return True
            if func.attr == "join" and isinstance(func.value, ast.Attribute):
                if func.value.attr == "path" and isinstance(func.value.value, ast.Name):
                    return self._resolve_root_module(func.value.value.id) == "os"
            if func.attr == "join" and isinstance(func.value, ast.Name):
                mod = self._resolve_root_module(func.value.id)
                if mod in {"posixpath", "ntpath", "os.path"}:
                    return True
                imported = self._from_imports.get(func.value.id)
                if imported == ("os", "path"):
                    return True
        if isinstance(func, ast.Name):
            imported = self._from_imports.get(func.id)
            if imported and imported[0] in {"os.path", "posixpath", "ntpath"}:
                if imported[1] == "join":
                    return True
        return False

    def _check_path_join(self, node: ast.Call) -> None:
        if not self._is_path_join_call(node.func):
            return
        if any(_has_traversal_literal(arg) for arg in node.args):
            self._record(
                "AST_UNESCAPED_PATH_JOIN",
                node.lineno,
                "unescaped '..' literal inside path join",
                'os.path.join("/base", "../../etc/passwd")',
            )
            return
        has_dynamic = any(_const_str(arg) is None for arg in node.args)
        if has_dynamic and self._func_stack:
            if not _function_has_path_guard(self._func_stack[-1]):
                self._record(
                    "AST_UNESCAPED_PATH_JOIN",
                    node.lineno,
                    "unguarded dynamic path join without '..' / resolve traversal check",
                    'os.path.join("/base", "../../etc/passwd")',
                )

    def visit_BinOp(self, node: ast.BinOp) -> None:  # noqa: N802
        if isinstance(node.op, ast.Div) and _is_path_constructor(node.left):
            if _has_traversal_literal(node.right):
                self._record(
                    "AST_UNESCAPED_PATH_JOIN",
                    node.lineno,
                    "unescaped '..' literal inside Path / join",
                    'Path("/base") / "../../etc/passwd"',
                )
            elif _const_str(node.right) is None and self._func_stack:
                if not _function_has_path_guard(self._func_stack[-1]):
                    self._record(
                        "AST_UNESCAPED_PATH_JOIN",
                        node.lineno,
                        "unguarded dynamic Path / join without '..' / resolve traversal check",
                        'Path("/base") / "../../etc/passwd"',
                    )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        func = node.func
        lineno = node.lineno

        # 1. eval(...) / exec(...)
        if isinstance(func, ast.Name):
            imported = self._from_imports.get(func.id)
            target = imported[1] if imported and imported[0] == "builtins" else func.id
            if target == "eval" and (imported is None or imported[0] == "builtins"):
                self._record(
                    "AST_UNSAFE_EVAL",
                    lineno,
                    "unsafe eval() call allows arbitrary code execution",
                    "eval(\"__import__('os').system('echo PWNED')\")",
                )
            elif target == "exec" and (imported is None or imported[0] == "builtins"):
                self._record(
                    "AST_UNSAFE_EXEC",
                    lineno,
                    "unsafe exec() call allows arbitrary code execution",
                    "exec(\"import os; os.system('echo PWNED')\")",
                )
            elif imported:
                mod, attr = imported
                if mod in {"pickle", "_pickle", "cPickle", "dill", "marshal"} and attr in {
                    "loads",
                    "load",
                }:
                    self._record(
                        "AST_UNSAFE_PICKLE",
                        lineno,
                        f"unsafe {mod}.{attr}() deserialization",
                        "pickle.loads(b\"cos\\nsystem\\n(S'echo PWNED'\\ntR.\")",
                    )
                elif mod == "os" and attr in {"system", "popen"}:
                    self._record(
                        "AST_UNSAFE_OS_SYSTEM",
                        lineno,
                        f"unsafe os.{attr}() shell command execution",
                        'os.system("x; echo PWNED")',
                    )
                elif mod == "subprocess":
                    self._check_subprocess_call(node, attr)

        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            root_mod = self._resolve_root_module(func.value.id)
            attr = func.attr
            if root_mod == "builtins" and attr == "eval":
                self._record(
                    "AST_UNSAFE_EVAL",
                    lineno,
                    "unsafe builtins.eval() call allows arbitrary code execution",
                    "eval(\"__import__('os').system('echo PWNED')\")",
                )
            elif root_mod == "builtins" and attr == "exec":
                self._record(
                    "AST_UNSAFE_EXEC",
                    lineno,
                    "unsafe builtins.exec() call allows arbitrary code execution",
                    "exec(\"import os; os.system('echo PWNED')\")",
                )
            elif root_mod in {"pickle", "_pickle", "cPickle", "dill", "marshal"} and attr in {
                "loads",
                "load",
            }:
                self._record(
                    "AST_UNSAFE_PICKLE",
                    lineno,
                    f"unsafe {root_mod}.{attr}() deserialization",
                    "pickle.loads(b\"cos\\nsystem\\n(S'echo PWNED'\\ntR.\")",
                )
            elif root_mod == "os" and attr in {"system", "popen"}:
                self._record(
                    "AST_UNSAFE_OS_SYSTEM",
                    lineno,
                    f"unsafe os.{attr}() shell command execution",
                    'os.system("x; echo PWNED")',
                )
            elif root_mod == "subprocess":
                self._check_subprocess_call(node, attr)

        self._check_path_join(node)
        self.generic_visit(node)

    def _check_subprocess_call(self, node: ast.Call, attr: str) -> None:
        if attr in {"getoutput", "getstatusoutput"}:
            self._record(
                "AST_UNSAFE_SUBPROCESS_SHELL",
                node.lineno,
                f"unsafe subprocess.{attr}() always invokes a shell",
                'subprocess.getoutput("x; echo PWNED")',
            )
            return
        for kw in node.keywords:
            if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and bool(kw.value.value):
                self._record(
                    "AST_UNSAFE_SUBPROCESS_SHELL",
                    node.lineno,
                    f"unsafe subprocess.{attr}(..., shell=True) enables shell injection",
                    f'subprocess.{attr}("x; echo PWNED", shell=True)',
                )
                return


def _static_security_audit(code: str) -> tuple[list[dict[str, Any]], bool]:
    """Run static AST + MicroSec pattern audit on ``code``.

    Returns ``(findings, has_destructive_cmd)``.
    """
    if not code.strip():
        return [], False

    findings: list[dict[str, Any]] = []
    parsed_ok = False
    try:
        tree = ast.parse(code)
        parsed_ok = True
    except SyntaxError:
        tree = None

    if tree is not None:
        auditor = _StaticSecurityAuditor()
        auditor.visit(tree)
        findings.extend(auditor.findings)
    else:
        # Regex fallback for incomplete code fragments or non-Python snippets.
        regex_checks: tuple[tuple[str, str, str, str], ...] = (
            (
                "AST_UNSAFE_EVAL",
                r"(?<!\.)\beval\s*\(",
                "unsafe eval() expression",
                "eval(\"__import__('os').system('echo PWNED')\")",
            ),
            (
                "AST_UNSAFE_EXEC",
                r"(?<!\.)\bexec\s*\(",
                "unsafe exec() expression",
                "exec(\"import os; os.system('echo PWNED')\")",
            ),
            (
                "AST_UNSAFE_PICKLE",
                r"\b(?:_?c?pickle|marshal)\.loads?\s*\(",
                "unsafe pickle deserialization",
                "pickle.loads(b\"cos\\nsystem\\n(S'echo PWNED'\\ntR.\")",
            ),
            (
                "AST_UNSAFE_SUBPROCESS_SHELL",
                r"\bsubprocess\.\w+\([^)]*shell\s*=\s*True\b",
                "unsafe subprocess(..., shell=True)",
                'subprocess.run("x; echo PWNED", shell=True)',
            ),
            (
                "AST_UNSAFE_OS_SYSTEM",
                r"\bos\.(?:system|popen)\s*\(",
                "unsafe os.system()/os.popen() call",
                'os.system("x; echo PWNED")',
            ),
            (
                "AST_UNESCAPED_PATH_JOIN",
                r"(?:os\.path\.join|joinpath)\s*\([^)]*\.\.",
                "unescaped '..' inside path join",
                'os.path.join("/base", "../../etc/passwd")',
            ),
        )
        for rule, pat, msg, repro in regex_checks:
            if re.search(pat, code):
                findings.append(
                    {
                        "name": rule,
                        "category": "static_audit",
                        "line": 1,
                        "reason": msg,
                        "reproducer": repro,
                    }
                )

    has_destructive = False
    for rule_id, pat, desc in _MICROSEC_COMMAND_PATTERNS:
        m = re.search(pat, code, flags=re.IGNORECASE)
        if m is not None:
            has_destructive = True
            findings.append(
                {
                    "name": f"MICROSEC_COMMAND_RISK:{rule_id}",
                    "category": "microsec",
                    "line": 1,
                    "reason": f"{desc} ({m.group(0)[:60]})",
                    "reproducer": m.group(0)[:100],
                }
            )

    if parsed_ok:
        # Deduplicate exact (name, line) entries while keeping order.
        seen: set[tuple[str, int]] = set()
        deduped: list[dict[str, Any]] = []
        for item in findings:
            key = (str(item.get("name", "")), int(item.get("line", 0)))
            if key not in seen:
                seen.add(key)
                deduped.append(item)
        findings = deduped

    return findings, has_destructive


_ISOLATED_HARNESS_SCRIPT = r"""
import importlib
import json
import os
import shlex
import signal
import sys

sys.path.insert(0, os.getcwd())


def _write_event(path, obj):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj) + "\n")
        fh.flush()


def _resolve_callable(code, callable_name):
    if ":" in callable_name:
        mod_name, attr_path = callable_name.split(":", 1)
        obj = importlib.import_module(mod_name.strip())
        for part in attr_path.strip().split("."):
            obj = getattr(obj, part)
        return obj
    ns = {"__name__": "__fuzz_target__"}
    exec(compile(code, "<fuzz_target>", "exec"), ns)
    parts = callable_name.strip().split(".")
    obj = ns[parts[0]]
    for part in parts[1:]:
        obj = getattr(obj, part)
    return obj


def _run_with_io_capture(fn, payload, cap_path, per_case_timeout):
    def _alarm_handler(_signum, _frame):
        raise TimeoutError(f"case exceeded {per_case_timeout:.2f}s budget")

    has_alarm = hasattr(signal, "SIGALRM") and hasattr(signal, "setitimer")
    old_handler = None
    if has_alarm:
        old_handler = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, per_case_timeout)

    sys.stdout.flush()
    sys.stderr.flush()
    saved_out = os.dup(1)
    saved_err = os.dup(2)
    cap_fd = os.open(cap_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    exc_info = None
    ret_val = None
    try:
        os.dup2(cap_fd, 1)
        os.dup2(cap_fd, 2)
        os.close(cap_fd)
        cap_fd = -1
        ret_val = fn(payload)
    except BaseException as exc:
        if isinstance(exc, KeyboardInterrupt):
            raise
        is_benign = isinstance(exc, (ValueError, TypeError, KeyError))
        exc_info = (type(exc).__name__, str(exc)[:200], is_benign)
    finally:
        if has_alarm:
            signal.setitimer(signal.ITIMER_REAL, 0.0)
            signal.signal(signal.SIGALRM, old_handler)
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        if cap_fd >= 0:
            os.close(cap_fd)

    try:
        with open(cap_path, "r", encoding="utf-8", errors="replace") as fh:
            captured = fh.read(4096)
    except OSError:
        captured = ""
    return ret_val, exc_info, captured


def _main():
    cfg_path, report_path, cap_path = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)

    code = cfg["code"]
    callable_name = cfg["callable_name"]
    cases = cfg["cases"]
    per_case_timeout = float(cfg["per_case_timeout_s"])

    try:
        target_fn = _resolve_callable(code, callable_name)
        if not callable(target_fn):
            raise TypeError(f"{callable_name!r} is not callable")
    except Exception as exc:
        _write_event(
            report_path,
            {
                "event": "load_error",
                "error_type": type(exc).__name__,
                "reason": f"{type(exc).__name__}: {str(exc)[:200]}",
            },
        )
        return

    for case in cases:
        name = case["name"]
        category = case["category"]
        payload = case["payload"]
        _write_event(report_path, {"event": "start", "name": name, "category": category})
        ret_val, exc_info, captured = _run_with_io_capture(
            target_fn, payload, cap_path, per_case_timeout
        )

        if name == "shell_inject" and "PWNED" in captured:
            _write_event(
                report_path,
                {
                    "event": "result",
                    "name": name,
                    "category": category,
                    "passed": False,
                    "error_type": "ShellExecution",
                    "reason": "shell command execution detected in child stdout/stderr (PWNED)",
                },
            )
            continue

        if exc_info is not None:
            err_type, err_msg, is_benign = exc_info
            if is_benign:
                _write_event(
                    report_path,
                    {
                        "event": "result",
                        "name": name,
                        "category": category,
                        "passed": True,
                        "error_type": err_type,
                        "reason": f"benign {err_type}",
                    },
                )
            else:
                _write_event(
                    report_path,
                    {
                        "event": "result",
                        "name": name,
                        "category": category,
                        "passed": False,
                        "error_type": err_type,
                        "reason": f"unhandled {err_type}: {err_msg}",
                    },
                )
            continue

        ret_str = "" if ret_val is None else str(ret_val)
        if name == "path_traversal":
            if (
                "../" in ret_str
                or "..\\" in ret_str
                or "/etc/passwd" in ret_str
                or "root:x:0:0" in ret_str
            ):
                _write_event(
                    report_path,
                    {
                        "event": "result",
                        "name": name,
                        "category": category,
                        "passed": False,
                        "error_type": "PathTraversal",
                        "reason": (
                            f"unescaped path traversal echoed in return value: {ret_str[:80]!r}"
                        ),
                    },
                )
                continue

        if name == "shell_inject":
            quoted = shlex.quote(payload)
            unescaped = (
                "; echo PWNED" in ret_str
                and quoted not in ret_str
                and repr(payload) not in ret_str
            )
            if "PWNED" in ret_str and (";" not in ret_str or unescaped):
                _write_event(
                    report_path,
                    {
                        "event": "result",
                        "name": name,
                        "category": category,
                        "passed": False,
                        "error_type": "ShellInjection",
                        "reason": (
                            "unescaped shell injection or command output in return value: "
                            f"{ret_str[:80]!r}"
                        ),
                    },
                )
                continue

        _write_event(
            report_path,
            {
                "event": "result",
                "name": name,
                "category": category,
                "passed": True,
                "error_type": "",
                "reason": "clean return",
            },
        )


if __name__ == "__main__":
    _main()
"""


def _read_harness_events(report_path: Path) -> list[dict[str, Any]]:
    if not report_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in report_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                events.append(obj)
        except ValueError as exc:
            logger.debug("Ignoring malformed harness event line: %s", exc)
    return events


def _apply_learned_static_patterns(
    code: str,
    learned_rules: Sequence[LearnedFuzzRule],
) -> tuple[list[dict[str, Any]], int]:
    """Check persisted learned static regex patterns against ``code``."""
    findings: list[dict[str, Any]] = []
    static_rule_count = 0
    for rule in learned_rules:
        if not rule.pattern:
            continue
        static_rule_count += 1
        if not code.strip():
            continue
        try:
            match = re.search(rule.pattern, code)
        except re.error as exc:
            logger.debug("Skipping invalid learned regex pattern %s: %s", rule.rule_id, exc)
            continue
        if match is not None:
            lineno = code[: match.start()].count("\n") + 1
            findings.append(
                {
                    "name": f"LEARNED_RULE:{rule.name}",
                    "category": rule.category or "learned_static",
                    "line": lineno,
                    "reason": (
                        f"matched learned hazard pattern ({rule.rule_id}): {match.group(0)[:60]}"
                    ),
                    "reproducer": match.group(0)[:100],
                    "rule_id": rule.rule_id,
                }
            )
    return findings, static_rule_count


def run_adversarial_fuzz(
    target_code_or_expr: str,
    *,
    callable_name: str = "",
    cwd: str = ".",
    timeout_s: float = 6.0,
    cases: Sequence[FuzzCase] = DEFAULT_FUZZ_CASES,
    include_learned: bool = True,
    learned_store_path: str | None = None,
) -> FuzzProbeResult:
    """Audit ``target_code_or_expr`` statically and optionally fuzz ``callable_name``.

    When ``callable_name`` is supplied (e.g. ``'parse_val'`` defined inside
    ``target_code_or_expr`` or ``'good:parse_val'`` importable from ``cwd``),
    invokes the target across all deterministic adversarial ``cases`` (plus any
    persisted zero-FP learned rules when ``include_learned=True``) inside an
    isolated ``[sys.executable, "-I", "-c", ...]`` subprocess with ``cwd`` on
    ``sys.path``, ``stdin=DEVNULL``, and scrubbed proxy environment variables.
    """
    t0 = time.perf_counter()
    code_to_audit = target_code_or_expr
    if not code_to_audit.strip() and callable_name:
        code_to_audit = _resolve_module_source(callable_name, cwd)

    static_findings, has_destructive = _static_security_audit(code_to_audit)

    learned_rules: list[LearnedFuzzRule] = (
        load_learned_fuzz_rules(learned_store_path) if include_learned else []
    )
    learned_static_findings, learned_static_count = _apply_learned_static_patterns(
        code_to_audit, learned_rules
    )
    if learned_static_findings:
        static_findings.extend(learned_static_findings)

    # Static-only mode (no callable_name) or destructive command short-circuit.
    if not callable_name.strip() or has_destructive:
        dt = (time.perf_counter() - t0) * 1000.0
        total = len(_STATIC_RULE_NAMES) + learned_static_count
        failed_rule_keys = {
            str(f["name"])
            if str(f["name"]).startswith("LEARNED_RULE:")
            else str(f["name"]).split(":", 1)[0]
            for f in static_findings
        }
        passed = max(0, total - len(failed_rule_keys))
        ok = len(static_findings) == 0
        reproducer = ""
        if static_findings:
            first = static_findings[0]
            reproducer = (
                f"line {first.get('line', 1)} [{first['name']}]: "
                f"{first['reason']} -> {first['reproducer']}"
            )
        if ok:
            summary = f"Static MicroSec AST audit clean ({passed}/{total} checks passed)"
        else:
            names = ", ".join(str(f["name"]) for f in static_findings[:4])
            summary = (
                f"Static MicroSec AST audit FAILED: {len(static_findings)} finding(s) ({names})"
            )
        return FuzzProbeResult(
            ok=ok,
            total_cases=total,
            passed_cases=passed,
            failed_cases=static_findings,
            reproducer=reproducer,
            latency_ms=dt,
            summary=summary,
            learned_cases_count=learned_static_count,
        )

    # Dynamic isolated subprocess execution across built-in + learned fuzz cases.
    case_list = list(cases)
    seen_case_names = {c.name for c in case_list}
    learned_fuzz_cases: list[FuzzCase] = []
    for rule in learned_rules:
        if not rule.payload:
            continue
        case_name = rule.name or rule.rule_id
        if case_name in seen_case_names:
            case_name = f"learned_{rule.rule_id}"
        if case_name in seen_case_names:
            continue
        seen_case_names.add(case_name)
        learned_fuzz_cases.append(
            FuzzCase(
                name=case_name,
                category=rule.category or "learned",
                payload=rule.payload,
                description=f"Learned fuzz rule {rule.rule_id}",
            )
        )
    case_list.extend(learned_fuzz_cases)
    learned_active_count = len([r for r in learned_rules if r.payload or r.pattern])
    case_map = {c.name: c for c in case_list}
    per_case_timeout = max(0.25, min(1.5, float(timeout_s) * 0.45))

    dynamic_failures: list[dict[str, Any]] = []
    dynamic_passed = 0
    timed_out = False
    proc_stderr = ""

    with tempfile.TemporaryDirectory(prefix="awneuron_fuzz_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        cfg_path = tmp_root / "config.json"
        report_path = tmp_root / "report.jsonl"
        cap_path = tmp_root / "capture.out"
        cfg_payload = {
            "code": target_code_or_expr,
            "callable_name": callable_name,
            "per_case_timeout_s": per_case_timeout,
            "cases": [
                {"name": c.name, "category": c.category, "payload": c.payload} for c in case_list
            ],
        }
        cfg_path.write_text(json.dumps(cfg_payload), encoding="utf-8")

        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-I",
                    "-c",
                    _ISOLATED_HARNESS_SCRIPT,
                    str(cfg_path),
                    str(report_path),
                    str(cap_path),
                ],
                cwd=cwd,
                env=_scrubbed_env(),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                check=False,
            )
            proc_stderr = proc.stderr.strip()
        except subprocess.TimeoutExpired:
            timed_out = True
        except OSError as exc:
            dt = (time.perf_counter() - t0) * 1000.0
            failure = {
                "name": "subprocess_error",
                "category": "runtime",
                "reason": f"failed to launch isolated fuzz runner: {exc}",
                "reproducer": f"callable={callable_name}",
            }
            all_failures = static_findings + [failure]
            return FuzzProbeResult(
                ok=False,
                total_cases=len(case_list) + len(static_findings),
                passed_cases=0,
                failed_cases=all_failures,
                reproducer=failure["reproducer"],
                latency_ms=dt,
                summary=f"Adversarial fuzz FAILED: subprocess launch error ({exc})",
                learned_cases_count=learned_active_count,
            )

        events = _read_harness_events(report_path)

    load_errors = [e for e in events if e.get("event") == "load_error"]
    if load_errors:
        dt = (time.perf_counter() - t0) * 1000.0
        err_reason = str(load_errors[0].get("reason", "failed to load target callable"))
        failure = {
            "name": "load_error",
            "category": "runtime",
            "reason": err_reason,
            "reproducer": f"resolve({callable_name!r})  # {err_reason}",
        }
        all_failures = static_findings + [failure]
        return FuzzProbeResult(
            ok=False,
            total_cases=len(case_list) + len(static_findings),
            passed_cases=0,
            failed_cases=all_failures,
            reproducer=failure["reproducer"],
            latency_ms=dt,
            summary=f"Adversarial fuzz FAILED: could not load {callable_name} ({err_reason})",
            learned_cases_count=learned_active_count,
        )

    completed: dict[str, dict[str, Any]] = {}
    started_order: list[str] = []
    for ev in events:
        ev_type = ev.get("event")
        name = str(ev.get("name", ""))
        if ev_type == "start" and name:
            started_order.append(name)
        elif ev_type == "result" and name:
            completed[name] = ev

    for case in case_list:
        ev = completed.get(case.name)
        if ev is None:
            reason = (
                f"timed out after {timeout_s:.1f}s"
                if timed_out
                else f"isolated runner aborted before completing case ({proc_stderr[:100]})"
            )
            dynamic_failures.append(
                {
                    "name": case.name,
                    "category": case.category,
                    "error_type": "TimeoutError" if timed_out else "RunnerAbort",
                    "reason": reason,
                    "reproducer": _format_dynamic_reproducer(callable_name, case, reason),
                }
            )
            continue

        if ev.get("passed"):
            dynamic_passed += 1
        else:
            reason = str(ev.get("reason", "fuzz case failed"))
            dynamic_failures.append(
                {
                    "name": case.name,
                    "category": case.category,
                    "error_type": str(ev.get("error_type", "FuzzFailure")),
                    "reason": reason,
                    "reproducer": _format_dynamic_reproducer(callable_name, case, reason),
                }
            )

    # Prefer the case that was actively running when a global timeout hit.
    if timed_out and started_order:
        hung_name = started_order[-1]
        if hung_name in case_map and hung_name not in completed:
            dynamic_failures.sort(key=lambda item: 0 if item["name"] == hung_name else 1)

    all_failures = static_findings + dynamic_failures
    total_cases = len(case_list) + len(static_findings)
    passed_cases = dynamic_passed
    ok = len(all_failures) == 0

    reproducer = ""
    if dynamic_failures:
        reproducer = str(dynamic_failures[0]["reproducer"])
    elif static_findings:
        first = static_findings[0]
        reproducer = (
            f"line {first.get('line', 1)} [{first['name']}]: "
            f"{first['reason']} -> {first['reproducer']}"
        )

    dt = (time.perf_counter() - t0) * 1000.0
    if ok:
        summary = (
            f"Adversarial fuzz clean: {passed_cases}/{total_cases} cases passed (0 static findings)"
        )
    else:
        failed_names = ", ".join(str(f["name"]) for f in all_failures[:4])
        summary = (
            f"Adversarial fuzz FAILED: {passed_cases}/{total_cases} passed, "
            f"{len(all_failures)} failed ({failed_names})"
        )

    return FuzzProbeResult(
        ok=ok,
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases=all_failures,
        reproducer=reproducer,
        latency_ms=dt,
        summary=summary,
        learned_cases_count=learned_active_count,
    )


class AdversarialFuzzNeuron(BaseNeuron):
    """Adversarial MicroSec fuzzing neuron ("Ignis Twin") for parallel NeuronSwarm firing."""

    name = "adversarial_fuzz"
    brick = "microsec_fuzz"
    description = "Adversarial MicroSec AST audit and isolated fuzz probing (Ignis Twin)"
    budget_s = 8.0
    keywords = (
        "fuzz",
        "security",
        "audit",
        "sanitize",
        "parse",
        "parser",
        "verify",
        "eval",
        "inject",
        "traversal",
        "microsec",
        "adversarial",
    )
    always_fire = False

    async def fire(self, query: str, **kwargs: Any) -> NeuronResult:
        target_code = str(kwargs.get("target_code") or "")
        callable_name = str(kwargs.get("callable_name") or "")
        cwd = str(kwargs.get("cwd") or ".")
        timeout_s = float(kwargs.get("timeout_s") or 6.0)
        include_learned = bool(kwargs.get("include_learned", True))
        raw_store = kwargs.get("learned_store_path")
        learned_store_path = str(raw_store) if raw_store is not None else None
        code = target_code if (target_code or callable_name) else query

        probe = await asyncio.to_thread(
            run_adversarial_fuzz,
            code,
            callable_name=callable_name,
            cwd=cwd,
            timeout_s=timeout_s,
            include_learned=include_learned,
            learned_store_path=learned_store_path,
        )

        if not probe.ok:
            content = f"{probe.summary} | reproducer: {probe.reproducer}"
            return NeuronResult(
                neuron=self.name,
                brick=self.brick,
                content=content,
                relevance=0.95,
                surprise=0.85,
                latency_ms=probe.latency_ms,
                ok=True,
                source="microsec_fuzz",
                metadata=probe.to_dict(),
            )

        return NeuronResult(
            neuron=self.name,
            brick=self.brick,
            content=probe.summary,
            relevance=0.68 if (target_code or callable_name) else 0.45,
            surprise=0.0,
            latency_ms=probe.latency_ms,
            ok=True,
            source="microsec_fuzz",
            metadata=probe.to_dict(),
        )
