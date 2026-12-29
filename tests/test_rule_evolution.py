"""Tests for Self-Evolving Immune System RuleEvolutionEngine and 0-FP gate."""

from __future__ import annotations

import json
from pathlib import Path

from awneuron.adversarial import DEFAULT_FUZZ_CASES, run_adversarial_fuzz
from awneuron.rule_evolution import (
    EvolutionReport,
    LearnedFuzzRule,
    RuleEvolutionEngine,
    load_learned_fuzz_rules,
)

_NAIVE_BOM_PARSER = """
def parse_bom_naive(raw: str) -> int:
    if not isinstance(raw, str):
        raise TypeError("expected string")
    if len(raw) > 128 or "\\x00" in raw or ".." in raw or ";" in raw:
        raise ValueError("unsafe input")
    text = raw.strip()
    if not text:
        raise ValueError("empty input")
    if text.startswith("\\ufeff"):
        raise RuntimeError("unhandled UTF-8 BOM prefix crash")
    return int(text)
"""

_NAIVE_NAN_PARSER = """
def parse_bucket(raw: str) -> int:
    if not isinstance(raw, str):
        raise TypeError("expected string")
    if len(raw) > 128 or "\\x00" in raw or ".." in raw or ";" in raw:
        raise ValueError("unsafe input")
    text = raw.strip()
    if not text:
        raise ValueError("empty input")
    val = float(text)
    assert val == val, "NaN slipped past validation"
    return int(val)
"""

_HARDENED_PARSER = """
import json


def parse_val(raw: str) -> int:
    if not isinstance(raw, str):
        raise TypeError("expected string")
    if len(raw) > 128 or "\\x00" in raw or ".." in raw or ";" in raw:
        raise ValueError("unsafe input")
    text = raw.strip()
    if not text:
        raise ValueError("empty input")
    if text.startswith("["):
        return len(json.loads(text))
    return int(text)
"""


def test_bom_payload_evolved_and_catches_naive_parser_on_next_fuzz(tmp_path: Path) -> None:
    store_path = tmp_path / "learned_fuzz_cases.jsonl"

    # Baseline: naive BOM parser slips past all 10 built-in fuzz vectors.
    before = run_adversarial_fuzz(
        _NAIVE_BOM_PARSER,
        callable_name="parse_bom_naive",
        learned_store_path=str(store_path),
    )
    assert before.ok is True
    assert before.total_cases == len(DEFAULT_FUZZ_CASES) == 10
    assert before.learned_cases_count == 0

    records = [
        {
            "receipt_id": "rec_pass_001",
            "verdict": "VERIFIED_PASS",
            "surprise": 0.1,
            "code": _HARDENED_PARSER,
        },
        {
            "receipt_id": "rec_fail_bom",
            "verdict": "TESTED_FAILED",
            "surprise": 0.87,
            "name": "utf8_bom_prefix",
            "category": "encoding",
            "failure_payload": "\ufeff999",
        },
    ]

    engine = RuleEvolutionEngine(store_path=store_path)
    report = engine.evolve_from_records(records)

    assert isinstance(report, EvolutionReport)
    assert report.inspected_receipts == 2
    assert report.candidates_distilled == 1
    assert len(report.promoted_rules) == 1
    assert report.rejected_false_positive == 0
    assert report.total_active_rules == 1
    assert store_path.is_file()

    promoted = report.promoted_rules[0]
    assert promoted.payload == "\ufeff999"
    assert promoted.source_receipt_id == "rec_fail_bom"
    assert promoted.source_surprise == 0.87
    assert promoted.fp_checks_passed >= 1
    assert promoted.promoted_at

    # Very next fuzz call automatically catches the naive BOM parser.
    after = run_adversarial_fuzz(
        _NAIVE_BOM_PARSER,
        callable_name="parse_bom_naive",
        learned_store_path=str(store_path),
    )
    assert after.ok is False
    assert after.learned_cases_count == 1
    assert after.total_cases == len(DEFAULT_FUZZ_CASES) + 1
    assert any(f["name"] == "utf8_bom_prefix" for f in after.failed_cases)
    assert "\\ufeff999" in after.reproducer or "\ufeff999" in after.reproducer

    # Hardened parser still passes all built-in + learned cases cleanly.
    hardened_res = run_adversarial_fuzz(
        _HARDENED_PARSER,
        callable_name="parse_val",
        learned_store_path=str(store_path),
    )
    assert hardened_res.ok is True
    assert hardened_res.total_cases == len(DEFAULT_FUZZ_CASES) + 1
    assert hardened_res.passed_cases == hardened_res.total_cases
    assert hardened_res.learned_cases_count == 1

    # Opting out via include_learned=False restores the 10-case built-in probe.
    no_learned = run_adversarial_fuzz(
        _NAIVE_BOM_PARSER,
        callable_name="parse_bom_naive",
        include_learned=False,
        learned_store_path=str(store_path),
    )
    assert no_learned.ok is True
    assert no_learned.total_cases == len(DEFAULT_FUZZ_CASES)
    assert no_learned.learned_cases_count == 0


def test_nan_payload_evolved_from_ledger_reproducer_catches_naive_parser(tmp_path: Path) -> None:
    store_path = tmp_path / "learned_fuzz_cases.jsonl"
    ledger_path = tmp_path / "ledger.jsonl"

    before = run_adversarial_fuzz(
        _NAIVE_NAN_PARSER,
        callable_name="parse_bucket",
        learned_store_path=str(store_path),
    )
    assert before.ok is True
    assert before.total_cases == 10

    ledger_entries = [
        {
            "version": 1,
            "key": "pass_key_1",
            "goal": "Parse integer safely",
            "tested_future": {
                "id": "fut_pass",
                "verdict": "VERIFIED_PASS",
                "surprise": 0.05,
                "what_worked": ["parse_val('42') == 42"],
            },
        },
        {
            "version": 1,
            "key": "fail_key_nan",
            "goal": "Parse bucket score",
            "tested_future": {
                "id": "fut_fail_nan",
                "verdict": "TESTED_FAILED",
                "surprise": 0.91,
                "reproducer": "parse_bucket('NaN')  # [nan_crash] unhandled AssertionError",
            },
        },
    ]
    ledger_path.write_text(
        "\n".join(json.dumps(e) for e in ledger_entries) + "\n",
        encoding="utf-8",
    )

    engine = RuleEvolutionEngine(store_path=store_path, ledger_path=ledger_path)
    report = engine.evolve_from_ledger(min_surprise=0.5)

    assert report.inspected_receipts == 2
    assert len(report.promoted_rules) == 1
    assert report.promoted_rules[0].payload == "NaN"
    assert report.promoted_rules[0].name == "nan_crash"
    assert report.rejected_false_positive == 0

    after = run_adversarial_fuzz(
        _NAIVE_NAN_PARSER,
        callable_name="parse_bucket",
        learned_store_path=str(store_path),
    )
    assert after.ok is False
    assert after.learned_cases_count == 1
    assert any(
        f["name"] == "nan_crash" and f.get("error_type") == "AssertionError"
        for f in after.failed_cases
    )


def test_overly_broad_rule_rejected_by_zero_fp_gate_and_never_persisted(tmp_path: Path) -> None:
    store_path = tmp_path / "learned_fuzz_cases.jsonl"

    records = [
        {
            "receipt_id": "rec_good_1",
            "verdict": "VERIFIED_PASS",
            "surprise": 0.05,
            "code": "def parse_safe(s: str) -> int:\n    return int(s.strip())\n",
        },
        {
            "receipt_id": "rec_bad_broad",
            "verdict": "REJECTED_MICROSEC",
            "surprise": 0.95,
            "name": "overly_broad_def",
            "pattern": r"def ",
        },
    ]

    engine = RuleEvolutionEngine(store_path=store_path)
    report = engine.evolve_from_records(records)

    assert report.candidates_distilled == 1
    assert report.promoted_rules == []
    assert report.rejected_false_positive >= 1
    assert report.total_active_rules == 0
    assert not store_path.exists()
    assert load_learned_fuzz_rules(store_path) == []

    # Direct gate check: pattern matching clean samples returns (False, fp_count >= 1).
    broad_rule = LearnedFuzzRule(
        rule_id="lfr_broad",
        name="broad_def",
        category="static_hazard",
        pattern=r"def ",
    )
    ok_pat, fp_pat = engine.verify_zero_false_positives(
        broad_rule,
        ["def clean_fn(x: str) -> str:\n    return x.strip()\n"],
    )
    assert ok_pat is False
    assert fp_pat >= 1

    # Direct gate check: payload breaking a hardened reference callable is rejected.
    breaking_rule = LearnedFuzzRule(
        rule_id="lfr_break",
        name="breaks_ref",
        category="learned",
        payload="BOOM_TRIGGER",
    )
    fragile_ref = """
def ref_callable(raw: str) -> str:
    if raw == "BOOM_TRIGGER":
        raise RuntimeError("reference broke")
    return raw
"""
    ok_pay, fp_pay = engine.verify_zero_false_positives(
        breaking_rule,
        [],
        clean_callable_code=fragile_ref,
    )
    assert ok_pay is False
    assert fp_pay >= 1


def test_learned_static_pattern_promoted_and_enforced_without_fp(tmp_path: Path) -> None:
    store_path = tmp_path / "learned_fuzz_cases.jsonl"
    engine = RuleEvolutionEngine(store_path=store_path)

    records = [
        {
            "receipt_id": "rec_pass_yaml",
            "verdict": "VERIFIED_PASS",
            "surprise": 0.0,
            "code": "import yaml\ndef load_cfg(raw: str):\n    return yaml.safe_load(raw)\n",
        },
        {
            "receipt_id": "rec_fail_yaml",
            "verdict": "REJECTED_MICROSEC",
            "surprise": 0.9,
            "name": "yaml_unsafe_load",
            "category": "security",
            "pattern": r"\byaml\.unsafe_load\s*\(",
        },
    ]

    report = engine.evolve_from_records(records)
    assert len(report.promoted_rules) == 1
    assert report.rejected_false_positive == 0

    unsafe_res = run_adversarial_fuzz(
        "import yaml\ndef load_bad(s: str):\n    return yaml.unsafe_load(s)\n",
        learned_store_path=str(store_path),
    )
    assert unsafe_res.ok is False
    assert unsafe_res.learned_cases_count == 1
    assert any(f["name"] == "LEARNED_RULE:yaml_unsafe_load" for f in unsafe_res.failed_cases)

    safe_res = run_adversarial_fuzz(
        "import yaml\ndef load_ok(s: str):\n    return yaml.safe_load(s)\n",
        learned_store_path=str(store_path),
    )
    assert safe_res.ok is True
    assert safe_res.learned_cases_count == 1
    assert safe_res.failed_cases == []


def test_dedup_min_surprise_fail_soft_and_env_defaults(
    tmp_path: Path,
    monkeypatch: object,
) -> None:
    store_path = tmp_path / "env_learned.jsonl"
    ledger_path = tmp_path / "env_ledger.jsonl"
    monkeypatch.setenv("AITHER_LEARNED_FUZZ_PATH", str(store_path))  # type: ignore[attr-defined]
    monkeypatch.setenv("AITHER_RECEIPT_LEDGER", str(ledger_path))  # type: ignore[attr-defined]

    # Fail-soft on missing store.
    assert load_learned_fuzz_rules() == []

    engine = RuleEvolutionEngine()
    assert engine.store_path == store_path
    assert engine.ledger_path == ledger_path

    # Low-surprise failure is ignored; high-surprise what_failed error is distilled.
    records = [
        {
            "receipt_id": "rec_low",
            "verdict": "TESTED_FAILED",
            "surprise": 0.2,
            "failure_payload": "ignored_low_surprise",
        },
        {
            "receipt_id": "rec_mixed",
            "verdict": "TESTED_MIXED",
            "surprise": 0.78,
            "what_failed": ["ZeroDivisionError when handling payload='0'"],
        },
    ]

    first = engine.evolve_from_records(records, min_surprise=0.5)
    assert first.candidates_distilled == 1
    assert len(first.promoted_rules) == 1
    assert first.promoted_rules[0].payload == "0"
    assert first.to_dict()["promoted_count"] == 1

    # Round-trip LearnedFuzzRule serialization.
    rule_dict = first.promoted_rules[0].to_dict()
    restored = LearnedFuzzRule.from_dict(rule_dict)
    assert restored == first.promoted_rules[0]

    # Second pass deduplicates cleanly without re-promoting or duplicating rows.
    second = engine.evolve_from_records(records, min_surprise=0.5)
    assert second.promoted_rules == []
    assert second.total_active_rules == 1
    assert len(load_learned_fuzz_rules()) == 1

    # Corrupt line in store is skipped fail-soft while valid rule remains readable.
    with store_path.open("a", encoding="utf-8") as fh:
        fh.write("{not-valid-json\n")
        fh.write('{"missing_required_fields": true}\n')
    loaded = load_learned_fuzz_rules()
    assert len(loaded) == 1
    assert loaded[0].payload == "0"
