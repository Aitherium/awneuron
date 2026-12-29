"""Tests for Adversarial MicroSec Fuzzing Neuron ("Ignis Twin") in awneuron."""

from __future__ import annotations

import json
from pathlib import Path

from awneuron import (
    DEFAULT_FUZZ_CASES,
    AdversarialFuzzNeuron,
    FuzzProbeResult,
    NeuronSwarm,
    run_adversarial_fuzz,
    verify_candidate_with_neurons_sync,
)
from awneuron.cli import main

_HARDENED_PARSER_CODE = """
import json

def parse_val(raw: str) -> int:
    if not isinstance(raw, str):
        raise TypeError("expected string")
    if len(raw) > 128 or "\\x00" in raw or ".." in raw or ";" in raw:
        raise ValueError("unsafe or oversized input")
    text = raw.strip()
    if not text:
        raise ValueError("empty input")
    if text.startswith("["):
        parsed = json.loads(text)
        return len(parsed)
    return int(text)
"""


def test_default_fuzz_cases_cover_all_ten_vectors() -> None:
    names = {c.name for c in DEFAULT_FUZZ_CASES}
    assert names == {
        "empty_str",
        "whitespace",
        "null_byte",
        "unicode_rtl",
        "path_traversal",
        "shell_inject",
        "sqli",
        "oversized",
        "negative_int",
        "json_deep",
    }


def test_static_audit_catches_eval_exec_pickle_subprocess_os_system_and_path_join() -> None:
    unsafe_snippets = [
        ("eval(user_input)", "AST_UNSAFE_EVAL"),
        ("exec(user_input)", "AST_UNSAFE_EXEC"),
        ("import pickle\npickle.loads(blob)", "AST_UNSAFE_PICKLE"),
        ("import subprocess\nsubprocess.run(cmd, shell=True)", "AST_UNSAFE_SUBPROCESS_SHELL"),
        ("import os\nos.system(cmd)", "AST_UNSAFE_OS_SYSTEM"),
        (
            'import os\ndef join_bad(p):\n    return os.path.join("/srv", p)\n',
            "AST_UNESCAPED_PATH_JOIN",
        ),
        (
            'import os\np = os.path.join("/srv", "../../etc/passwd")\n',
            "AST_UNESCAPED_PATH_JOIN",
        ),
    ]
    for code, expected_rule in unsafe_snippets:
        res = run_adversarial_fuzz(code)
        assert isinstance(res, FuzzProbeResult)
        assert res.ok is False, f"expected {expected_rule} failure for: {code}"
        assert res.reproducer, f"expected minimal reproducer for {expected_rule}"
        assert any(f["name"] == expected_rule for f in res.failed_cases)


def test_static_audit_does_not_false_positive_on_safe_code() -> None:
    safe_code = """
import os
import subprocess

def run_safe(model, name: str) -> str:
    model.eval()
    if ".." in name or os.path.isabs(name):
        raise ValueError("invalid path")
    subprocess.run(["echo", "ok"], shell=False, check=False)
    return os.path.join("/srv/data", name)
"""
    res = run_adversarial_fuzz(safe_code)
    assert res.ok is True
    assert res.passed_cases == res.total_cases
    assert res.failed_cases == []


def test_naive_eval_parser_caught_with_reproducer() -> None:
    naive_code = """
def parse_val(s: str):
    return eval(s)
"""
    res = run_adversarial_fuzz(naive_code, callable_name="parse_val")
    assert res.ok is False
    assert res.reproducer
    assert any(f["name"] == "AST_UNSAFE_EVAL" for f in res.failed_cases)


def test_naive_os_system_parser_caught_with_reproducer() -> None:
    naive_code = """
import os

def run_cmd(s: str) -> int:
    return os.system(s)
"""
    res = run_adversarial_fuzz(naive_code, callable_name="run_cmd")
    assert res.ok is False
    assert res.reproducer
    failed_names = {f["name"] for f in res.failed_cases}
    assert "AST_UNSAFE_OS_SYSTEM" in failed_names
    assert "shell_inject" in failed_names


def test_naive_recursion_error_and_zero_division_caught() -> None:
    rec_code = """
def parse_nested(s: str) -> int:
    if s.startswith("["):
        return 1 + parse_nested(s)
    return len(s)
"""
    res_rec = run_adversarial_fuzz(rec_code, callable_name="parse_nested")
    assert res_rec.ok is False
    assert "RecursionError" in res_rec.reproducer
    assert any(
        f["name"] == "json_deep" and f.get("error_type") == "RecursionError"
        for f in res_rec.failed_cases
    )

    zdiv_code = """
def inverse_len(s: str) -> float:
    return 100.0 / len(s)
"""
    res_zdiv = run_adversarial_fuzz(zdiv_code, callable_name="inverse_len")
    assert res_zdiv.ok is False
    assert "ZeroDivisionError" in res_zdiv.reproducer
    assert any(
        f["name"] == "empty_str" and f.get("error_type") == "ZeroDivisionError"
        for f in res_zdiv.failed_cases
    )


def test_naive_path_traversal_echo_caught() -> None:
    code = """
def build_path(s: str) -> str:
    return "/var/data/" + s
"""
    res = run_adversarial_fuzz(code, callable_name="build_path")
    assert res.ok is False
    assert any(f["name"] == "path_traversal" for f in res.failed_cases)
    assert "../../etc/passwd" in res.reproducer


def test_hardened_parser_passes_all_fuzz_cases_inline_and_module(tmp_path: Path) -> None:
    inline_res = run_adversarial_fuzz(_HARDENED_PARSER_CODE, callable_name="parse_val")
    assert inline_res.ok is True
    assert inline_res.total_cases == len(DEFAULT_FUZZ_CASES)
    assert inline_res.passed_cases == inline_res.total_cases
    assert inline_res.failed_cases == []
    assert inline_res.reproducer == ""

    mod_file = tmp_path / "good.py"
    mod_file.write_text(_HARDENED_PARSER_CODE, encoding="utf-8")
    mod_res = run_adversarial_fuzz("", callable_name="good:parse_val", cwd=str(tmp_path))
    assert mod_res.ok is True
    assert mod_res.total_cases == len(DEFAULT_FUZZ_CASES)
    assert mod_res.passed_cases == mod_res.total_cases
    assert mod_res.failed_cases == []


def test_adversarial_fuzz_neuron_in_swarm_and_verify_helper() -> None:
    swarm = NeuronSwarm([AdversarialFuzzNeuron()])

    bad_report = swarm.fire_sync(
        "audit naive parser",
        only=["adversarial_fuzz"],
        target_code="def bad(s):\n    return 1 / len(s)\n",
        callable_name="bad",
    )
    assert len(bad_report.results) == 1
    bad_nr = bad_report.results[0]
    assert bad_nr.neuron == "adversarial_fuzz"
    assert bad_nr.brick == "microsec_fuzz"
    assert bad_nr.surprise >= 0.75
    assert "reproducer:" in bad_nr.content

    good_report = swarm.fire_sync(
        "audit hardened parser",
        only=["adversarial_fuzz"],
        target_code=_HARDENED_PARSER_CODE,
        callable_name="parse_val",
    )
    good_nr = good_report.results[0]
    assert good_nr.surprise == 0.0
    assert "clean" in good_nr.content.lower()

    ver_bad = verify_candidate_with_neurons_sync(
        "verify unsafe parser candidate",
        only=["microsec"],
        include_fuzz=True,
        target_code="def bad(s):\n    return eval(s)\n",
        callable_name="bad",
    )
    assert ver_bad.microsec_blocked is True
    assert "microsec_fuzz" in ver_bad.risk_bricks
    assert ver_bad.reproducer

    ver_good = verify_candidate_with_neurons_sync(
        "verify hardened parser candidate",
        only=["adversarial_fuzz"],
        include_fuzz=True,
        target_code=_HARDENED_PARSER_CODE,
        callable_name="parse_val",
    )
    assert ver_good.microsec_blocked is False
    assert "microsec_fuzz" in ver_good.clean_bricks


def test_cli_fuzz_json_end_to_end(tmp_path: Path, capsys: object) -> None:
    mod_file = tmp_path / "good.py"
    mod_file.write_text(_HARDENED_PARSER_CODE, encoding="utf-8")

    rc_ok = main(["fuzz", "--callable", "good:parse_val", "--cwd", str(tmp_path), "--json"])
    assert rc_ok == 0
    out_ok = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out_ok["ok"] is True
    assert out_ok["passed_cases"] == out_ok["total_cases"] == len(DEFAULT_FUZZ_CASES)

    rc_bad = main(
        [
            "fuzz",
            "--code",
            "def bad(s):\n    return eval(s)\n",
            "--callable",
            "bad",
            "--json",
        ]
    )
    assert rc_bad == 1
    out_bad = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out_bad["ok"] is False
    assert out_bad["reproducer"]
    assert out_bad["failed_cases"]


def test_timeout_and_proxy_env_scrubbing(monkeypatch: object) -> None:
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9999")  # type: ignore[attr-defined]
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9999")  # type: ignore[attr-defined]

    env_check_code = """
import os

def check_no_proxy(s: str) -> str:
    if os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY"):
        raise RuntimeError("proxy leaked into isolated fuzz runner")
    raise ValueError("rejected")
"""
    res_env = run_adversarial_fuzz(env_check_code, callable_name="check_no_proxy")
    assert res_env.ok is True
    assert res_env.passed_cases == res_env.total_cases

    hang_code = """
import time

def hang_on_empty(s: str) -> int:
    if s == "":
        time.sleep(5.0)
    return len(s)
"""
    res_timeout = run_adversarial_fuzz(hang_code, callable_name="hang_on_empty", timeout_s=1.0)
    assert res_timeout.ok is False
    assert any(
        f["name"] == "empty_str" and f.get("error_type") == "TimeoutError"
        for f in res_timeout.failed_cases
    )
    assert "empty_str" in res_timeout.reproducer
